'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Database,
  FileCode2,
  Pill,
  Search,
  ShieldCheck,
  Upload,
} from 'lucide-react';
import { authFetch, getStoredUser, loginDemoUser, AuthUser } from '@/lib/auth';

interface RxLineItem {
  raw_text?: string;
  drug_name: string;
  strength: string;
  formulation: string;
  dose: string;
  route: string;
  frequency: string;
  frequency_per_day: number;
  duration_days: number;
  field_confidence?: Record<string, number>;
  uncertain_fields?: string[];
  resolved?: boolean;
  ambiguous?: boolean;
  matched_medicine?: {
    id: string;
    brand_name: string;
    generic_name: string;
    strength: string;
    formulation: string;
  } | null;
}

interface RxQueueItem {
  id: string;
  patient_id: string;
  patient_age: number;
  patient_weight_kg: number | null;
  patient_allergies?: string[];
  min_confidence: number;
  interaction_status?: string;
  kb_version?: string;
  status: string;
  verified_by?: string;
  verified_role?: string;
  fhir_bundle?: Record<string, unknown>;
  items: RxLineItem[];
  safety_flags: Array<{
    type: string;
    severity: string;
    drug: string;
    detail: string;
  }>;
}

interface MedicineRow {
  id: string;
  brand_name: string;
  generic_name: string;
  strength: string;
  formulation: string;
  route: string;
  manufacturer: string;
  status: string;
  submitted_by?: string;
}

export default function SafeRxPharmacistPage() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [tab, setTab] = useState<'queue' | 'catalogue' | 'fhir'>('queue');
  const [queue, setQueue] = useState<RxQueueItem[]>([]);
  const [medicines, setMedicines] = useState<MedicineRow[]>([]);
  const [pendingMeds, setPendingMeds] = useState<MedicineRow[]>([]);
  const [medQuery, setMedQuery] = useState('');
  const [msg, setMsg] = useState<string | null>(null);
  const [selectedFhir, setSelectedFhir] = useState<RxQueueItem | null>(null);

  // Image upload state (Gemini 3.8 Flash multimodal)
  const [rxFile, setRxFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);

  // Structured / Preset tester
  const [drugName, setDrugName] = useState('Dolo');
  const [strength, setStrength] = useState('650 mg');
  const [freqConf, setFreqConf] = useState(0.67);
  const [age, setAge] = useState(42);
  const [weight, setWeight] = useState(68);
  const [allergies, setAllergies] = useState('Penicillin');
  const [currentMeds, setCurrentMeds] = useState('');

  // Add Medicine form
  const [newBrand, setNewBrand] = useState('Telma 40');
  const [newGeneric, setNewGeneric] = useState('Telmisartan');
  const [newStrength, setNewStrength] = useState('40 mg');
  const [newStrengthMg, setNewStrengthMg] = useState(40);
  const [newForm, setNewForm] = useState('Tablet');
  const [newMfg, setNewMfg] = useState('Glenmark');
  const [extractingLabel, setExtractingLabel] = useState(false);

  // Inline OCR Item-Correction Editor state (keyed by rx.id)
  const [editingRxId, setEditingRxId] = useState<string | null>(null);
  const [draftItems, setDraftItems] = useState<RxLineItem[]>([]);

  const loadAll = async (q = medQuery) => {
    const [qRes, mRes] = await Promise.all([
      authFetch('/api/pharmacist/queue?include_all=true'),
      authFetch(`/api/medicines/search?q=${encodeURIComponent(q)}`),
    ]);
    if (qRes.ok) {
      const d = await qRes.json();
      setQueue(d.queue || []);
      if (!selectedFhir && d.queue?.length) setSelectedFhir(d.queue[0]);
    }
    if (mRes.ok) {
      const m = await mRes.json();
      setMedicines(m.medicines || []);
    }
    const pRes = await authFetch('/api/medicines/pending-verification');
    if (pRes.ok) {
      const p = await pRes.json();
      setPendingMeds(p.pending || []);
    } else {
      setPendingMeds([]);
    }
  };

  useEffect(() => {
    const init = async () => {
      let current = getStoredUser();
      if (!current || !['PHARMACIST', 'ADMIN', 'DOCTOR', 'PATIENT'].includes(current.role)) {
        current = await loginDemoUser('pharm001', 'demo');
      }
      setUser(current);
      await loadAll('');
    };
    init().catch((e) => setMsg(String(e)));
  }, []);

  const switchRole = async (userId: string) => {
    const next = await loginDemoUser(userId, 'demo');
    setUser(next);
    setMsg(`Switched role to ${next.name} (${next.role})`);
    await loadAll(medQuery);
  };

  const handleImageUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!rxFile) return;
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append('patient_id', 'pat001');
      fd.append('patient_age', String(age));
      fd.append('patient_weight_kg', String(weight));
      fd.append('patient_allergies', allergies);
      fd.append('current_meds', currentMeds);
      fd.append('file', rxFile);
      const res = await authFetch('/api/prescriptions/upload', { method: 'POST', body: fd });
      const d = await res.json();
      if (res.ok) {
        setMsg(`Gemini 3.8 Flash extracted ${d.id}: ${d.status} (min conf ${Math.round(d.min_confidence * 100)}%)`);
        await loadAll();
      } else {
        setMsg(d.detail || 'Upload failed');
      }
    } finally {
      setUploading(false);
    }
  };

  const handleStructuredRun = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await authFetch('/api/prescriptions/digitize', {
      method: 'POST',
      body: JSON.stringify({
        patient_id: 'pat001',
        patient_age: Number(age),
        patient_weight_kg: Number(weight),
        patient_allergies: allergies.split(',').map((s) => s.trim()).filter(Boolean),
        current_meds: currentMeds.split(',').map((s) => s.trim()).filter(Boolean),
        items: [
          {
            raw_text: `${drugName} ${strength}`,
            drug_name: drugName,
            strength,
            formulation: 'Tablet',
            dose: '1 tablet',
            route: 'oral',
            frequency: 'twice daily',
            frequency_per_day: 2,
            duration_days: 5,
            confidence: {
              drug_name: 0.98,
              strength: 0.95,
              dose: 0.94,
              route: 0.96,
              frequency: Number(freqConf),
              duration: 0.93,
            },
          },
        ],
      }),
    });
    const d = await res.json();
    if (res.ok) {
      setMsg(`SafeRx ${d.id} -> ${d.status} (${d.safety_flags.length} flags · ${d.interaction_status})`);
      await loadAll();
    } else {
      setMsg(d.detail || 'Evaluation failed');
    }
  };

  const startEditRx = (rx: RxQueueItem) => {
    if (editingRxId === rx.id) {
      setEditingRxId(null);
      setDraftItems([]);
    } else {
      setEditingRxId(rx.id);
      setDraftItems(rx.items.map((it) => ({ ...it })));
    }
  };

  const updateDraftField = (idx: number, field: keyof RxLineItem, value: string | number) => {
    setDraftItems((prev) => prev.map((it, i) => (i === idx ? { ...it, [field]: value } : it)));
  };

  const handleReviewRx = async (rxId: string, decision: string) => {
    const payload: Record<string, unknown> = {
      decision,
      notes: `Action by ${user?.user_id} (${user?.role})`,
    };
    if (editingRxId === rxId && draftItems.length > 0) {
      payload.corrected_items = draftItems;
    }
    const res = await authFetch(`/api/prescriptions/${rxId}/review`, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    const d = await res.json();
    if (res.ok) {
      setMsg(`Updated ${rxId} -> ${d.status}${editingRxId === rxId ? ' (with inline OCR corrections)' : ''}`);
      setEditingRxId(null);
      setDraftItems([]);
      await loadAll();
    } else {
      setMsg(d.detail || 'Not authorized for this step');
    }
  };

  const handleLabelPhotoExtract = async (file: File | null) => {
    if (!file) return;
    setExtractingLabel(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      const res = await authFetch('/api/medicines/extract-label', { method: 'POST', body: fd });
      const d = await res.json();
      if (res.ok && d.extracted) {
        setNewBrand(d.extracted.brand_name || '');
        setNewGeneric(d.extracted.generic_name || '');
        setNewStrength(d.extracted.strength || '');
        setNewStrengthMg(Number(d.extracted.strength_mg || 0));
        setNewForm(d.extracted.formulation || 'Tablet');
        setNewMfg(d.extracted.manufacturer || '');
        setMsg(`Gemini (${d.extracted.extraction_model}) extracted packaging label (${Math.round((d.extracted.confidence || 0) * 100)}% conf). Review & submit.`);
      }
    } finally {
      setExtractingLabel(false);
    }
  };

  const handleSubmitMedicine = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await authFetch('/api/medicines/submit', {
      method: 'POST',
      body: JSON.stringify({
        brand_name: newBrand,
        generic_name: newGeneric,
        strength: newStrength,
        strength_mg: Number(newStrengthMg),
        formulation: newForm,
        route: 'oral',
        manufacturer: newMfg,
      }),
    });
    const d = await res.json();
    if (res.ok) {
      setMsg(d.duplicate ? d.message : `Submitted ${d.brand_name} as PENDING_VERIFICATION.`);
      await loadAll();
    }
  };

  const handleVerifyMedicine = async (medId: string, decision: 'VERIFIED' | 'REJECTED') => {
    const res = await authFetch(`/api/medicines/${medId}/verify`, {
      method: 'POST',
      body: JSON.stringify({ decision, notes: `Catalogue review by ${user?.user_id}` }),
    });
    const d = await res.json();
    if (res.ok) {
      setMsg(`Medicine ${medId} -> ${d.status}`);
      await loadAll();
    } else {
      setMsg(d.detail || 'Only Pharmacist/Admin can verify medicines');
    }
  };

  return (
    <div className="min-h-screen bg-zinc-50 px-6 py-8">
      <div className="mx-auto max-w-6xl space-y-6">
        {/* Header + Clean Role Switcher */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <Link href="/login" className="inline-flex items-center gap-1.5 text-sm text-zinc-500 hover:text-zinc-900">
              <ArrowLeft className="h-4 w-4" /> Workspaces
            </Link>
            <h1 className="mt-1 text-2xl font-semibold text-zinc-900">
              PSID-02 · SafeRx Prescription Digitizer &amp; Medicine Knowledge Base
            </h1>
            <p className="text-xs text-zinc-500">
              Active User: <strong className="text-zinc-900">{user?.name} ({user?.role})</strong> · LangGraph + Gemini 3.8 Flash + 90% Per-Field Gate
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button onClick={() => switchRole('pharm001')} className={`rounded-lg border px-3 py-1.5 text-xs font-medium ${user?.role === 'PHARMACIST' ? 'bg-emerald-600 text-white border-emerald-600' : 'bg-white hover:bg-zinc-100'}`}>
              Pharmacist (pharm001)
            </button>
            <button onClick={() => switchRole('doc001')} className={`rounded-lg border px-3 py-1.5 text-xs font-medium ${user?.role === 'DOCTOR' ? 'bg-sky-600 text-white border-sky-600' : 'bg-white hover:bg-zinc-100'}`}>
              Doctor (doc001)
            </button>
            <button onClick={() => switchRole('pat001')} className={`rounded-lg border px-3 py-1.5 text-xs font-medium ${user?.role === 'PATIENT' ? 'bg-rose-600 text-white border-rose-600' : 'bg-white hover:bg-zinc-100'}`}>
              Patient (pat001)
            </button>
          </div>
        </div>

        {msg && <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-sm text-emerald-900">{msg}</div>}

        {/* Clean Tabs */}
        <div className="flex gap-2 border-b border-zinc-200 pb-2 text-sm">
          <button onClick={() => setTab('queue')} className={`rounded-lg px-3 py-1.5 font-medium ${tab === 'queue' ? 'bg-zinc-900 text-white' : 'text-zinc-600 hover:bg-white'}`}>
            Rx Pipeline &amp; Review ({queue.length})
          </button>
          <button onClick={() => setTab('catalogue')} className={`rounded-lg px-3 py-1.5 font-medium ${tab === 'catalogue' ? 'bg-zinc-900 text-white' : 'text-zinc-600 hover:bg-white'}`}>
            Universal Medicine KB ({medicines.length}) · Pending ({pendingMeds.length})
          </button>
          <button onClick={() => setTab('fhir')} className={`rounded-lg px-3 py-1.5 font-medium ${tab === 'fhir' ? 'bg-zinc-900 text-white' : 'text-zinc-600 hover:bg-white'}`}>
            FHIR R4 &amp; Provenance
          </button>
        </div>

        {tab === 'queue' && (
          <div className="space-y-6">
            {/* Input Row: Image Upload + Structured Simulator */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
              <form onSubmit={handleImageUpload} className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
                <div className="flex items-center gap-2 font-semibold text-zinc-900">
                  <Upload className="h-4 w-4 text-emerald-600" /> Upload Rx Image (Gemini 3.8 Flash)
                </div>
                <input
                  type="file"
                  accept="image/*"
                  onChange={(e) => setRxFile(e.target.files?.[0] || null)}
                  className="w-full text-xs"
                />
                <button
                  type="submit"
                  disabled={!rxFile || uploading}
                  className="w-full rounded-lg bg-zinc-900 px-3 py-2 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50"
                >
                  {uploading ? 'Extracting with Gemini...' : 'Extract & Run Safety Graph'}
                </button>
              </form>

              <form onSubmit={handleStructuredRun} className="lg:col-span-2 rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-zinc-900 text-sm">Test Per-Field 90% Gate &amp; Safety Rules</span>
                  <div className="flex gap-1.5 text-[11px]">
                    <button type="button" onClick={() => { setDrugName('Dolo'); setStrength('650 mg'); setFreqConf(0.67); setCurrentMeds(''); }} className="rounded border px-2 py-0.5 hover:bg-zinc-100">67% Freq</button>
                    <button type="button" onClick={() => { setDrugName('Ecosprin'); setStrength('150 mg'); setFreqConf(0.95); setCurrentMeds('Warf'); }} className="rounded border px-2 py-0.5 hover:bg-zinc-100">Warfarin+Aspirin</button>
                    <button type="button" onClick={() => { setDrugName('Mox'); setStrength('500 mg'); setFreqConf(0.96); setAllergies('Penicillin'); setCurrentMeds(''); }} className="rounded border px-2 py-0.5 hover:bg-zinc-100">Penicillin Allergy</button>
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-2 md:grid-cols-6">
                  <input value={drugName} onChange={(e) => setDrugName(e.target.value)} placeholder="Brand" className="rounded-lg border px-2.5 py-1.5 text-xs" />
                  <input value={strength} onChange={(e) => setStrength(e.target.value)} placeholder="Strength" className="rounded-lg border px-2.5 py-1.5 text-xs" />
                  <input type="number" step="0.01" min="0" max="1" value={freqConf} onChange={(e) => setFreqConf(Number(e.target.value))} title="Frequency Confidence" className="rounded-lg border px-2.5 py-1.5 text-xs" />
                  <input type="number" value={age} onChange={(e) => setAge(Number(e.target.value))} placeholder="Age" className="rounded-lg border px-2.5 py-1.5 text-xs" />
                  <input value={allergies} onChange={(e) => setAllergies(e.target.value)} placeholder="Allergies" className="rounded-lg border px-2.5 py-1.5 text-xs" />
                  <input value={currentMeds} onChange={(e) => setCurrentMeds(e.target.value)} placeholder="Current Meds" className="rounded-lg border px-2.5 py-1.5 text-xs" />
                </div>
                <button type="submit" className="rounded-lg bg-emerald-600 px-4 py-2 text-xs font-medium text-white hover:bg-emerald-700">
                  Run LangGraph Safety Pipeline
                </button>
              </form>
            </div>

            {/* Queue Cards */}
            <div className="space-y-4">
              {queue.map((rx) => (
                <div key={rx.id} className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Pill className="h-4 w-4 text-emerald-600" />
                      <span className="font-semibold text-zinc-900">{rx.id}</span>
                      <span className="text-xs text-zinc-500">
                        Patient {rx.patient_id} · Age {rx.patient_age} · {rx.patient_weight_kg ?? 'Missing'} kg · KB {rx.kb_version}
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="rounded-full bg-zinc-100 px-2.5 py-0.5 text-[11px] font-medium text-zinc-700">
                        {rx.interaction_status}
                      </span>
                      <span className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                        rx.status === 'PRESCRIBER_CONFIRMATION_REQUIRED'
                          ? 'bg-sky-100 text-sky-800'
                          : rx.status === 'NEEDS_PHARMACIST_REVIEW'
                          ? 'bg-amber-100 text-amber-800'
                          : rx.status === 'PHARMACIST_VERIFIED' || rx.status === 'REVIEW_READY'
                          ? 'bg-emerald-100 text-emerald-800'
                          : 'bg-rose-100 text-rose-800'
                      }`}>
                        {rx.status}
                      </span>
                    </div>
                  </div>

                  {/* Per-Line Resolved + Per-Field Confidence (or Inline Editor) */}
                  {editingRxId === rx.id ? (
                    <div className="space-y-2 rounded-xl border border-sky-200 bg-sky-50/40 p-3">
                      <div className="text-xs font-semibold text-sky-900">Inline OCR Correction Editor (saved on Confirm / Verify)</div>
                      {draftItems.map((it, idx) => (
                        <div key={idx} className="grid grid-cols-2 gap-2 rounded-lg border bg-white p-2.5 text-xs md:grid-cols-6">
                          <div>
                            <label className="text-[10px] text-zinc-500">Brand / Drug</label>
                            <input value={it.drug_name} onChange={(e) => updateDraftField(idx, 'drug_name', e.target.value)} className="mt-0.5 w-full rounded border px-2 py-1" />
                          </div>
                          <div>
                            <label className="text-[10px] text-zinc-500">Strength</label>
                            <input value={it.strength} onChange={(e) => updateDraftField(idx, 'strength', e.target.value)} className="mt-0.5 w-full rounded border px-2 py-1" />
                          </div>
                          <div>
                            <label className="text-[10px] text-zinc-500">Dose</label>
                            <input value={it.dose} onChange={(e) => updateDraftField(idx, 'dose', e.target.value)} className="mt-0.5 w-full rounded border px-2 py-1" />
                          </div>
                          <div>
                            <label className="text-[10px] text-zinc-500">Frequency</label>
                            <input value={it.frequency} onChange={(e) => updateDraftField(idx, 'frequency', e.target.value)} className="mt-0.5 w-full rounded border px-2 py-1" />
                          </div>
                          <div>
                            <label className="text-[10px] text-zinc-500">Freq / day</label>
                            <input type="number" min={1} value={it.frequency_per_day} onChange={(e) => updateDraftField(idx, 'frequency_per_day', Number(e.target.value))} className="mt-0.5 w-full rounded border px-2 py-1" />
                          </div>
                          <div>
                            <label className="text-[10px] text-zinc-500">Days</label>
                            <input type="number" min={1} value={it.duration_days} onChange={(e) => updateDraftField(idx, 'duration_days', Number(e.target.value))} className="mt-0.5 w-full rounded border px-2 py-1" />
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
                      {rx.items.map((it, idx) => (
                        <div key={idx} className="rounded-xl border bg-zinc-50 p-3 text-xs space-y-1.5">
                          <div className="font-semibold text-zinc-900">
                            {it.matched_medicine
                              ? `${it.matched_medicine.brand_name} → ${it.matched_medicine.generic_name} (${it.matched_medicine.strength} ${it.matched_medicine.formulation})`
                              : `${it.drug_name} ${it.strength} (UNRESOLVED)`}
                          </div>
                          <div className="text-zinc-600">
                            {it.dose} · {it.route} · {it.frequency} · {it.duration_days} days
                          </div>
                          {it.field_confidence && (
                            <div className="flex flex-wrap gap-1 pt-1">
                              {Object.entries(it.field_confidence).map(([field, score]) => (
                                <span
                                  key={field}
                                  className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                                    score < 0.9 ? 'bg-rose-100 text-rose-800 font-semibold' : 'bg-emerald-100 text-emerald-800'
                                  }`}
                                >
                                  {field}: {Math.round(score * 100)}%
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Safety Flags */}
                  {rx.safety_flags.length > 0 && (
                    <div className="space-y-1.5">
                      {rx.safety_flags.map((f, idx) => (
                        <div key={idx} className="flex items-start gap-2 rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-800">
                          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                          <span><strong>[{f.severity}] {f.type} ({f.drug}):</strong> {f.detail}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Role-Gated Action Buttons */}
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                    <div className="flex flex-wrap gap-2">
                      {rx.status !== 'PHARMACIST_VERIFIED' && rx.status !== 'REJECTED' && (user?.role === 'DOCTOR' || user?.role === 'PHARMACIST' || user?.role === 'ADMIN') && (
                        <button onClick={() => startEditRx(rx)} className="rounded-lg border bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100">
                          {editingRxId === rx.id ? 'Cancel Edit' : 'Edit OCR Fields'}
                        </button>
                      )}
                      {rx.status === 'PRESCRIBER_CONFIRMATION_REQUIRED' && (user?.role === 'DOCTOR' || user?.role === 'ADMIN') && (
                        <button onClick={() => handleReviewRx(rx.id, 'CONFIRMED')} className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-700">
                          Confirm Unclear Instructions (Doctor)
                        </button>
                      )}
                      {(rx.status === 'NEEDS_PHARMACIST_REVIEW' || rx.status === 'REVIEW_READY') && (user?.role === 'PHARMACIST' || user?.role === 'ADMIN') && (
                        <button onClick={() => handleReviewRx(rx.id, 'VERIFIED')} className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-700">
                          <CheckCircle2 className="h-3.5 w-3.5" /> Verify &amp; Sign Off (Pharmacist)
                        </button>
                      )}
                      {rx.status !== 'PHARMACIST_VERIFIED' && rx.status !== 'REJECTED' && (user?.role === 'PHARMACIST' || user?.role === 'DOCTOR' || user?.role === 'ADMIN') && (
                        <button onClick={() => handleReviewRx(rx.id, 'REJECTED')} className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-700">
                          Reject
                        </button>
                      )}
                    </div>
                    <button onClick={() => { setSelectedFhir(rx); setTab('fhir'); }} className="text-xs font-medium text-zinc-600 hover:text-zinc-900">
                      View FHIR Bundle →
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {tab === 'catalogue' && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            {/* Controlled Add Medicine */}
            <form onSubmit={handleSubmitMedicine} className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
              <div className="flex items-center gap-2 font-semibold text-zinc-900">
                <Database className="h-4 w-4 text-emerald-600" /> Submit New Medicine
              </div>
              <p className="text-xs text-zinc-500">Saved as <code className="font-mono">PENDING_VERIFICATION</code> until a Pharmacist verifies composition &amp; strength.</p>
              <div className="rounded-lg border border-dashed border-zinc-300 bg-zinc-50 p-2.5 text-xs space-y-1">
                <div className="font-medium text-zinc-700">
                  {extractingLabel ? 'Extracting label via Gemini 3.8 Flash...' : 'Optional: Auto-fill from Packaging Photo (Gemini 3.8 Flash)'}
                </div>
                <input type="file" accept="image/*" onChange={(e) => handleLabelPhotoExtract(e.target.files?.[0] || null)} className="w-full text-[11px]" />
              </div>
              <input value={newBrand} onChange={(e) => setNewBrand(e.target.value)} placeholder="Brand Name" className="w-full rounded-lg border px-3 py-1.5 text-xs" required />
              <input value={newGeneric} onChange={(e) => setNewGeneric(e.target.value)} placeholder="Generic Ingredient" className="w-full rounded-lg border px-3 py-1.5 text-xs" required />
              <div className="grid grid-cols-2 gap-2">
                <input value={newStrength} onChange={(e) => setNewStrength(e.target.value)} placeholder="Strength (e.g. 40 mg)" className="rounded-lg border px-3 py-1.5 text-xs" required />
                <input type="number" value={newStrengthMg} onChange={(e) => setNewStrengthMg(Number(e.target.value))} placeholder="mg" className="rounded-lg border px-3 py-1.5 text-xs" />
              </div>
              <div className="grid grid-cols-2 gap-2">
                <input value={newForm} onChange={(e) => setNewForm(e.target.value)} placeholder="Formulation" className="rounded-lg border px-3 py-1.5 text-xs" />
                <input value={newMfg} onChange={(e) => setNewMfg(e.target.value)} placeholder="Manufacturer" className="rounded-lg border px-3 py-1.5 text-xs" />
              </div>
              <button type="submit" className="w-full rounded-lg bg-zinc-900 px-3 py-2 text-xs font-medium text-white">Submit for Pharmacist Review</button>
            </form>

            {/* Verified Search + Pending Queue */}
            <div className="lg:col-span-2 space-y-4">
              {pendingMeds.length > 0 && (
                <div className="rounded-2xl border border-amber-200 bg-amber-50/50 p-4 space-y-2">
                  <div className="flex items-center gap-2 text-sm font-semibold text-amber-900">
                    <ShieldCheck className="h-4 w-4" /> Pending Pharmacist Verification ({pendingMeds.length})
                  </div>
                  {pendingMeds.map((pm) => (
                    <div key={pm.id} className="flex flex-wrap items-center justify-between gap-2 rounded-xl border bg-white p-3 text-xs">
                      <div>
                        <strong>{pm.brand_name}</strong> ({pm.generic_name} · {pm.strength} {pm.formulation}) · by {pm.submitted_by}
                      </div>
                      {(user?.role === 'PHARMACIST' || user?.role === 'ADMIN') ? (
                        <div className="flex gap-1.5">
                          <button onClick={() => handleVerifyMedicine(pm.id, 'VERIFIED')} className="rounded bg-emerald-600 px-2.5 py-1 text-white">Verify &amp; Publish</button>
                          <button onClick={() => handleVerifyMedicine(pm.id, 'REJECTED')} className="rounded bg-rose-600 px-2.5 py-1 text-white">Reject</button>
                        </div>
                      ) : (
                        <span className="text-zinc-500">Pharmacist role required</span>
                      )}
                    </div>
                  ))}
                </div>
              )}

              <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-zinc-900 text-sm">Verified Master Catalogue</span>
                  <div className="flex gap-1.5">
                    <input value={medQuery} onChange={(e) => setMedQuery(e.target.value)} placeholder="Search Dolo, Paracetamol, 650 mg..." className="rounded-lg border px-2.5 py-1 text-xs" />
                    <button onClick={() => loadAll(medQuery)} className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2.5 py-1 text-xs text-white">
                      <Search className="h-3 w-3" /> Search
                    </button>
                  </div>
                </div>
                <div className="max-h-80 overflow-y-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b text-zinc-500">
                      <tr>
                        <th className="py-1.5">Brand</th>
                        <th className="py-1.5">Generic</th>
                        <th className="py-1.5">Strength</th>
                        <th className="py-1.5">Form</th>
                        <th className="py-1.5">Manufacturer</th>
                      </tr>
                    </thead>
                    <tbody>
                      {medicines.map((m) => (
                        <tr key={m.id} className="border-b last:border-0">
                          <td className="py-1.5 font-semibold">{m.brand_name}</td>
                          <td className="py-1.5">{m.generic_name}</td>
                          <td className="py-1.5">{m.strength}</td>
                          <td className="py-1.5">{m.formulation}</td>
                          <td className="py-1.5 text-zinc-500">{m.manufacturer}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        )}

        {tab === 'fhir' && (
          <div className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
            <div className="flex items-center gap-2 font-semibold text-zinc-900">
              <FileCode2 className="h-4 w-4 text-emerald-600" /> FHIR R4 Bundle &amp; Provenance ({selectedFhir?.id || 'Select an Rx'})
            </div>
            <pre className="max-h-96 overflow-auto rounded-xl bg-zinc-900 p-4 text-xs text-emerald-300">
              {JSON.stringify(selectedFhir?.fhir_bundle || {}, null, 2)}
            </pre>
          </div>
        )}
      </div>
    </div>
  );
}
