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
  food_timing?: string;
  timing_slots?: string;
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
  doctor_id?: string;
  patient_age: number | null;
  patient_weight_kg: number | null;
  patient_allergies?: string[];
  min_confidence: number;
  interaction_status?: string;
  kb_version?: string;
  status: string;
  verified_by?: string;
  verified_role?: string;
  pharmacist_notes?: string | null;
  override_notes?: string | null;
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

export default function SafeRxWorkspace({
  embedded = false,
  forcedRole,
}: {
  embedded?: boolean;
  forcedRole?: 'ADMIN' | 'DOCTOR' | 'PATIENT' | 'PHARMACIST';
}) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [fromPortal, setFromPortal] = useState<string | null>(null);
  const [tab, setTab] = useState<'queue' | 'catalogue' | 'fhir'>('queue');
  const [queue, setQueue] = useState<RxQueueItem[]>([]);
  const [medicines, setMedicines] = useState<MedicineRow[]>([]);
  const [pendingMeds, setPendingMeds] = useState<MedicineRow[]>([]);
  const [medQuery, setMedQuery] = useState('');
  const [msg, setMsg] = useState<string | null>(null);
  const [selectedFhir, setSelectedFhir] = useState<RxQueueItem | null>(null);

  // Image upload & scanning state
  const [rxFile, setRxFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [scanResult, setScanResult] = useState<RxQueueItem | null>(null);
  const [scanError, setScanError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileSelect = (file: File | null) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setRxFile(file);
    setPreviewUrl(file ? URL.createObjectURL(file) : null);
    setScanResult(null);
    setScanError(null);
    setMsg(null);
  };

  // Structured / Preset tester
  const [drugName, setDrugName] = useState('Dolo');
  const [strength, setStrength] = useState('650 mg');
  const [freqConf, setFreqConf] = useState(0.67);
  const [patientId, setPatientId] = useState('pat001');
  const [prescriberId, setPrescriberId] = useState('doc001');
  const [patients, setPatients] = useState<{ id: string; name: string; age?: number | null; weight_kg?: number | null; allergies: string[]; current_meds: string[] }[]>([]);
  const [allergies, setAllergies] = useState('');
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
  const [scanner, setScanner] = useState<{ scanned_prescriptions: number; reviewed_fields: number; has_data: boolean; per_field: Record<string, { reviewed: number; accuracy_pct: number | null; error_rate_when_confident_pct: number | null }> } | null>(null);
  const [draftItems, setDraftItems] = useState<RxLineItem[]>([]);

  const loadAll = async (q = medQuery) => {
    const [qRes, mRes] = await Promise.all([
      authFetch('/api/prescriptions'),
      authFetch(`/api/medicines/search?q=${encodeURIComponent(q)}`),
    ]);
    if (qRes.ok) {
      const d = await qRes.json();
      setQueue(d.prescriptions || []);
      if (!selectedFhir && d.prescriptions?.length) setSelectedFhir(d.prescriptions[0]);
    }
    const smRes = await authFetch('/api/saferx/scanner-metrics');
    if (smRes.ok) setScanner(await smRes.json());
    const ptRes = await authFetch('/api/registry/patients');
    if (ptRes.ok) setPatients((await ptRes.json()).patients || []);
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
      const from = typeof window !== 'undefined' ? new URLSearchParams(window.location.search).get('from') : null;
      if (from && ['patient', 'doctor', 'admin'].includes(from)) {
        setFromPortal(from);
      }
      const expectedRole =
        forcedRole ||
        (from === 'patient' ? 'PATIENT' : from === 'doctor' ? 'DOCTOR' : from === 'admin' ? 'ADMIN' : null);
      const defaultUserId =
        expectedRole === 'PATIENT' ? 'pat001'
        : expectedRole === 'DOCTOR' ? 'doc001'
        : expectedRole === 'ADMIN' ? 'admin001'
        : 'pharm001';
      let current = getStoredUser();
      if (expectedRole) {
        if (!current || current.role !== expectedRole) {
          current = await loginDemoUser(defaultUserId, 'demo');
        }
      } else if (!current || !['PHARMACIST', 'DOCTOR', 'PATIENT', 'ADMIN'].includes(current.role)) {
        current = await loginDemoUser('pharm001', 'demo');
      }
      setUser(current);
      if (current?.role === 'ADMIN') {
        setTab('catalogue');
      }
      await loadAll('');
    };
    init().catch((e) => setMsg(String(e)));
  }, [forcedRole]);

  const switchRole = async (userId: string) => {
    const next = await loginDemoUser(userId, 'demo');
    setUser(next);
    setMsg(`Switched role to ${next.name} (${next.role})`);
    await loadAll(medQuery);
  };

  const compressRxImage = async (file: File): Promise<File> => {
    if (file.size <= 350 * 1024) return file;
    return new Promise((resolve) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        URL.revokeObjectURL(url);
        const maxDim = 1400;
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(img.width * scale);
        canvas.height = Math.round(img.height * scale);
        const ctx = canvas.getContext('2d');
        if (!ctx) return resolve(file);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        canvas.toBlob(
          (blob) => {
            if (!blob) return resolve(file);
            resolve(new File([blob], file.name.replace(/\.[^.]+$/, '.jpg'), { type: 'image/jpeg' }));
          },
          'image/jpeg',
          0.85,
        );
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        resolve(file);
      };
      img.src = url;
    });
  };

  const handleImageUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!rxFile) return;
    setUploading(true);
    setScanError(null);
    setScanResult(null);
    setMsg(null);
    try {
      const uploadFile = await compressRxImage(rxFile);
      const fd = new FormData();
      fd.append('patient_id', patientId);
      if (user?.role === 'PHARMACIST') fd.append('prescriber_id', prescriberId);
      fd.append('extra_allergies', allergies);
      fd.append('extra_current_meds', currentMeds);
      fd.append('file', uploadFile);
      const res = await authFetch('/api/prescriptions/upload', { method: 'POST', body: fd });
      const d = await res.json();
      if (res.ok) {
        setScanResult(d);
        setMsg(`Prescription ${d.id} scanned and checked for safety.`);
        await loadAll();
      } else {
        setScanError(d.detail || 'Upload failed');
      }
    } catch {
      setScanError('Could not reach the prescription scanner. Please try again.');
    } finally {
      setUploading(false);
    }
  };

  const handleStructuredRun = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await authFetch('/api/prescriptions/digitize', {
      method: 'POST',
      body: JSON.stringify({
        patient_id: patientId,
        prescriber_id: user?.role === 'PHARMACIST' ? prescriberId : undefined,
        extra_allergies: allergies.split(',').map((s) => s.trim()).filter(Boolean),
        extra_current_meds: currentMeds.split(',').map((s) => s.trim()).filter(Boolean),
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

  // Doctor / Pharmacist multi-medicine prescription builder
  const [rxLines, setRxLines] = useState([
    { drug_name: 'Dolo', strength: '650 mg', frequency_per_day: 2, duration_days: 3, confidence: 0.96 },
  ]);

  const addRxLine = () => {
    setRxLines((prev) => [
      ...prev,
      { drug_name: '', strength: '', frequency_per_day: 2, duration_days: 5, confidence: 0.98 },
    ]);
  };

  const updateRxLine = (idx: number, field: string, value: string | number) => {
    setRxLines((prev) => prev.map((line, i) => (i === idx ? { ...line, [field]: value } : line)));
  };

  const removeRxLine = (idx: number) => {
    setRxLines((prev) => (prev.length > 1 ? prev.filter((_, i) => i !== idx) : prev));
  };

  const handleMultiRxSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const validLines = rxLines.filter((l) => l.drug_name.trim());
    if (validLines.length === 0) return;
    const res = await authFetch('/api/prescriptions/digitize', {
      method: 'POST',
      body: JSON.stringify({
        patient_id: patientId,
        prescriber_id: user?.role === 'DOCTOR' ? user.user_id : prescriberId,
        extra_allergies: allergies.split(',').map((s) => s.trim()).filter(Boolean),
        extra_current_meds: currentMeds.split(',').map((s) => s.trim()).filter(Boolean),
        items: validLines.map((l) => ({
          raw_text: `${l.drug_name} ${l.strength}`,
          drug_name: l.drug_name,
          strength: l.strength,
          formulation: 'Tablet',
          dose: '1 tablet',
          route: 'oral',
          frequency: `${l.frequency_per_day}x daily`,
          frequency_per_day: Number(l.frequency_per_day),
          duration_days: Number(l.duration_days),
          confidence: {
            drug_name: 0.98,
            strength: 0.96,
            dose: 0.96,
            route: 0.98,
            frequency: Number(l.confidence),
            duration: 0.96,
          },
        })),
      }),
    });
    const d = await res.json();
    if (res.ok) {
      setMsg(`Prescription ${d.id} checked -> ${d.status} (${d.safety_flags.length} safety note(s)).`);
      await loadAll();
    } else {
      setMsg(d.detail || 'Could not submit prescription');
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

  const handleReviewRx = async (rx: RxQueueItem, decision: string) => {
    let notes = '';
    const serious = rx.safety_flags.filter((f) => ['HIGH', 'CRITICAL'].includes(f.severity));
    if ((decision === 'VERIFIED' || decision === 'CONFIRMED') && serious.length) {
      notes = window.prompt(`${serious.length} HIGH/CRITICAL flag(s). Write your clinical reason / justification (10+ chars, shown to patient) or cancel:`) || '';
      if (!notes.trim()) return;
    }
    if (decision === 'REJECTED') {
      notes = window.prompt('Reason for rejecting?') || '';
      if (!notes) return;
    }
    const res = await authFetch(`/api/prescriptions/${rx.id}/review`, {
      method: 'POST',
      body: JSON.stringify({ decision, notes }),
    });
    const d = await res.json();
    if (res.ok) {
      setMsg(`Updated ${rx.id} -> ${d.status}`);
      await loadAll();
    } else {
      setMsg(d.detail || 'Not authorized for this step');
    }
  };

  const handleAmendRx = async (rxId: string) => {
    const res = await authFetch(`/api/prescriptions/${rxId}/amend`, {
      method: 'POST',
      body: JSON.stringify({ corrected_items: draftItems, notes: `Corrected by ${user?.user_id}` }),
    });
    const d = await res.json();
    if (res.ok) {
      setMsg(`Corrections saved and all safety rules re-run: ${rxId} -> ${d.status} (${d.safety_flags.length} flags)`);
      setEditingRxId(null);
      setDraftItems([]);
      await loadAll();
    } else {
      setMsg(d.detail || 'Could not save corrections');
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

  const visibleQueue = React.useMemo(() => {
    const seen = new Set<string>();
    return queue.filter((rx) => {
      const sig = `${rx.patient_id}::${rx.items.map((it) => `${it.drug_name.trim().toLowerCase()}|${(it.strength || '').trim().toLowerCase()}`).join(';')}`;
      if (seen.has(sig)) return false;
      seen.add(sig);
      return true;
    });
  }, [queue]);

  const dashboardHref =
    fromPortal === 'patient' ? '/patient'
    : fromPortal === 'doctor' ? '/doctor'
    : fromPortal === 'admin' ? '/admin'
    : user?.role === 'ADMIN' ? '/admin'
    : user?.role === 'DOCTOR' ? '/doctor'
    : user?.role === 'PATIENT' ? '/patient'
    : '/login';

  const opdHref = fromPortal ? `/opd?from=${fromPortal}` : '/opd';

  return (
    <div className={embedded ? 'space-y-6' : 'min-h-screen bg-zinc-50 px-6 py-8'}>
      <div className={embedded ? 'space-y-6' : 'mx-auto max-w-6xl space-y-6'}>
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            {!embedded && (
              <div className="flex items-center gap-3 text-sm">
                <Link href={dashboardHref} className="inline-flex items-center gap-1.5 font-medium text-zinc-700 hover:text-zinc-900">
                  <ArrowLeft className="h-4 w-4" /> Back to {fromPortal === 'patient' || user?.role === 'PATIENT' ? 'My Care' : fromPortal === 'doctor' || user?.role === 'DOCTOR' ? 'Doctor Dashboard' : fromPortal === 'admin' || user?.role === 'ADMIN' ? 'Admin Dashboard' : 'Sign In'}
                </Link>
                {user?.role !== 'PHARMACIST' && (
                  <>
                    <span className="text-zinc-300">|</span>
                    <Link href={opdHref} className="text-xs font-medium text-violet-700 hover:underline">
                      {user?.role === 'PATIENT' ? 'My OPD Wait Time' : 'OPD Queue'}
                    </Link>
                  </>
                )}
              </div>
            )}
            <h1 className="mt-1 text-2xl font-semibold text-zinc-900">
              {user?.role === 'PATIENT' ? 'My Prescriptions & Upload' : user?.role === 'ADMIN' ? 'Medicine Catalogue & Prescription Review' : 'Prescription Safety & Pharmacy Desk'}
            </h1>
            <p className="text-xs text-zinc-500">
              Active User: <strong className="text-zinc-900">{user?.name} ({user?.role})</strong> · Patient allergies, dosage &amp; interaction checks
            </p>
          </div>
          {!embedded && (
            !fromPortal ? (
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
            ) : (
              <Link href="/login" className="rounded-lg border bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100">
                Switch Account
              </Link>
            )
          )}
        </div>

        {msg && <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-sm text-emerald-900">{msg}</div>}

        {/* Clean Tabs (Patients do not see full Medicine Catalogue or technical provenance) */}
        <div className="flex gap-2 border-b border-zinc-200 pb-2 text-sm">
          <button onClick={() => setTab('queue')} className={`rounded-lg px-3 py-1.5 font-medium ${tab === 'queue' ? 'bg-zinc-900 text-white' : 'text-zinc-600 hover:bg-white'}`}>
            {user?.role === 'PATIENT' ? `My Prescriptions (${visibleQueue.length})` : `Prescriptions & Review (${visibleQueue.length})`}
          </button>
          {user?.role !== 'PATIENT' && (
            <>
              <button onClick={() => setTab('catalogue')} className={`rounded-lg px-3 py-1.5 font-medium ${tab === 'catalogue' ? 'bg-zinc-900 text-white' : 'text-zinc-600 hover:bg-white'}`}>
                Medicine Catalogue ({medicines.length}) · Pending ({pendingMeds.length})
              </button>
              <button onClick={() => setTab('fhir')} className={`rounded-lg px-3 py-1.5 font-medium ${tab === 'fhir' ? 'bg-zinc-900 text-white' : 'text-zinc-600 hover:bg-white'}`}>
                Digital Record Details
              </button>
            </>
          )}
        </div>

        {tab === 'queue' && (
          <div className="space-y-6">
            {/* Role-specific Input Row */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
              {/* Only Patient & Pharmacist can upload a handwritten prescription image; Admin manages catalogue, Doctor writes Rx */}
              {(user?.role === 'PATIENT' || user?.role === 'PHARMACIST') && (
                <div className={`${user?.role === 'PATIENT' || previewUrl || scanResult || scanError ? 'lg:col-span-3' : ''} rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm`}>
                  <style>{`
                    @keyframes rxScanLine {
                      0% { top: 4%; opacity: 0.9; }
                      50% { top: 92%; opacity: 1; }
                      100% { top: 4%; opacity: 0.9; }
                    }
                  `}</style>
                  <div className={`grid grid-cols-1 gap-6 ${user?.role === 'PATIENT' || previewUrl || scanResult || scanError ? 'lg:grid-cols-2' : ''}`}>
                    {/* Left half: Upload form + live scanning preview */}
                    <form onSubmit={handleImageUpload} className="space-y-3">
                      <div className="flex items-center gap-2 font-semibold text-zinc-900">
                        <Upload className="h-4 w-4 text-emerald-600" /> Upload Handwritten Prescription Photo
                      </div>
                      <p className="text-xs text-zinc-500">
                        Upload a clear photo of your prescription. Non-prescription photos are automatically blocked, and medicines &amp; food timings are checked for safety.
                      </p>
                      {user?.role !== 'PATIENT' && (
                        <select value={patientId} onChange={(e) => setPatientId(e.target.value)} className="w-full rounded-lg border px-2 py-1.5 text-xs" aria-label="Patient">
                          {patients.map((p) => <option key={p.id} value={p.id}>{p.name} ({p.id})</option>)}
                        </select>
                      )}
                      {(user?.role === 'PHARMACIST' || user?.role === 'PATIENT') && (
                        <input value={prescriberId} onChange={(e) => setPrescriberId(e.target.value)} placeholder="Prescribing Doctor ID (e.g. doc001)" className="w-full rounded-lg border px-2 py-1.5 text-xs" />
                      )}
                      <label className="flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-xl border-2 border-dashed border-emerald-300 bg-emerald-50/40 px-4 py-4 text-center transition hover:border-emerald-500 hover:bg-emerald-50">
                        <Upload className="h-5 w-5 text-emerald-600" />
                        <span className="text-xs font-semibold text-zinc-800">
                          {rxFile ? `Selected: ${rxFile.name}` : 'Click to Choose Prescription Photo (JPG / PNG)'}
                        </span>
                        <span className="text-[11px] text-zinc-500">Reads medicines, strengths &amp; Before/After Food ticks</span>
                        <input
                          type="file"
                          accept="image/*"
                          onChange={(e) => handleFileSelect(e.target.files?.[0] || null)}
                          className="hidden"
                        />
                      </label>

                      {previewUrl && (
                        <div className="relative overflow-hidden rounded-xl border border-zinc-200 bg-zinc-950/5">
                          <img
                            src={previewUrl}
                            alt="Uploaded prescription preview"
                            className={`max-h-72 w-full object-contain transition ${uploading ? 'brightness-90' : ''}`}
                          />
                          {uploading && (
                            <div className="pointer-events-none absolute inset-0 bg-emerald-950/20">
                              <div
                                className="absolute inset-x-0 h-1 bg-gradient-to-r from-transparent via-emerald-400 to-transparent shadow-[0_0_14px_3px_rgba(52,211,153,0.85)]"
                                style={{ animation: 'rxScanLine 2s ease-in-out infinite' }}
                              />
                              <div className="absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full bg-zinc-900/85 px-3 py-1 text-[11px] font-medium text-emerald-300 shadow">
                                Scanning prescription &amp; checking safety...
                              </div>
                            </div>
                          )}
                        </div>
                      )}

                      <button
                        type="submit"
                        disabled={uploading}
                        onClick={(e) => {
                          if (!rxFile) {
                            e.preventDefault();
                            setMsg('Please choose a prescription photo first.');
                          }
                        }}
                        className="w-full rounded-lg bg-emerald-600 px-3 py-2.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                      >
                        {uploading ? 'Scanning Prescription...' : 'Upload & Check Safety'}
                      </button>
                    </form>

                    {/* Right half: Live scan progress, guardrail rejection, or readable extracted result */}
                    {(user?.role === 'PATIENT' || previewUrl || scanResult || scanError) && (
                      <div className="flex flex-col justify-between rounded-xl border border-zinc-200 bg-zinc-50/70 p-4">
                        {uploading ? (
                          <div className="space-y-3 py-4">
                            <div className="flex items-center gap-2 text-sm font-semibold text-emerald-800">
                              <span className="inline-block h-2.5 w-2.5 animate-ping rounded-full bg-emerald-500" />
                              Reading your prescription...
                            </div>
                            <div className="space-y-2 text-xs text-zinc-600">
                              <div className="rounded-lg border border-emerald-100 bg-white px-3 py-2">1. Verifying image is a valid medical prescription</div>
                              <div className="rounded-lg border border-emerald-100 bg-white px-3 py-2">2. Extracting medicine names, strengths &amp; Before/After Food ticks</div>
                              <div className="rounded-lg border border-emerald-100 bg-white px-3 py-2">3. Checking patient allergies &amp; drug interactions</div>
                            </div>
                          </div>
                        ) : scanError ? (
                          <div className="space-y-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-rose-900">
                            <div className="flex items-center gap-2 text-sm font-semibold">
                              <AlertTriangle className="h-4 w-4 text-rose-600" />
                              {scanError.toLowerCase().includes('guardrail') || scanError.toLowerCase().includes('not a') || scanError.toLowerCase().includes('medical prescription')
                                ? 'Image Rejected by Safety Check'
                                : 'Unable to Scan Prescription'}
                            </div>
                            <p className="text-xs leading-relaxed text-rose-800">{scanError}</p>
                            <button
                              type="button"
                              onClick={() => handleFileSelect(null)}
                              className="rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-800 hover:bg-rose-100"
                            >
                              Choose a Different Photo
                            </button>
                          </div>
                        ) : scanResult ? (
                          <div className="space-y-3">
                            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 pb-2">
                              <div className="flex items-center gap-2 text-sm font-semibold text-zinc-900">
                                <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                                Extracted Prescription ({scanResult.id})
                              </div>
                              <span className="rounded-full bg-emerald-100 px-2.5 py-0.5 text-[11px] font-medium text-emerald-800">
                                {scanResult.status.replaceAll('_', ' ')}
                              </span>
                            </div>

                            <div className="space-y-2">
                              {scanResult.items.map((item, idx) => (
                                <div key={idx} className="rounded-xl border border-zinc-200 bg-white p-3 text-xs">
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <div className="flex items-center gap-1.5 font-semibold text-zinc-900">
                                      <Pill className="h-3.5 w-3.5 text-emerald-600" />
                                      {item.drug_name} {item.strength}
                                    </div>
                                    <span className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                                      item.food_timing && item.food_timing !== 'Not specified'
                                        ? 'bg-sky-50 text-sky-800 border border-sky-200'
                                        : 'bg-zinc-100 text-zinc-600'
                                    }`}>
                                      {item.food_timing || 'Food timing not marked'}
                                    </span>
                                  </div>
                                  <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-zinc-600">
                                    <span>Dose: <strong className="text-zinc-800">{item.dose}</strong></span>
                                    <span>Schedule: <strong className="text-zinc-800">{item.frequency}</strong></span>
                                    <span>Duration: <strong className="text-zinc-800">{item.duration_days} days</strong></span>
                                    {item.timing_slots && (
                                      <span>Slots: <strong className="text-zinc-800">{item.timing_slots}</strong></span>
                                    )}
                                  </div>
                                </div>
                              ))}
                            </div>

                            {scanResult.safety_flags && scanResult.safety_flags.length > 0 ? (
                              <div className="space-y-1.5 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                                <div className="flex items-center gap-1.5 font-semibold">
                                  <AlertTriangle className="h-3.5 w-3.5 text-amber-600" /> Safety Notes
                                </div>
                                {scanResult.safety_flags.map((flag, i) => (
                                  <div key={i} className="text-[11px]">
                                    <strong>{flag.severity} ({flag.drug}):</strong> {flag.detail}
                                  </div>
                                ))}
                              </div>
                            ) : (
                              <div className="flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
                                <ShieldCheck className="h-4 w-4 text-emerald-600" />
                                No allergy or drug interaction conflicts detected.
                              </div>
                            )}
                          </div>
                        ) : (
                          <div className="flex h-full flex-col items-center justify-center py-8 text-center text-xs text-zinc-500">
                            <ShieldCheck className="mb-2 h-7 w-7 text-emerald-500/70" />
                            <p className="font-medium text-zinc-700">Prescription Scan Results</p>
                            <p className="mt-1 max-w-xs text-[11px]">
                              Select a prescription photo and click <strong>Upload &amp; Check Safety</strong> to see extracted medicines, Before/After Food instructions, and safety checks here.
                            </p>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Doctor & Pharmacist Digital Prescription Builder (with + Add Medicine); Admin & Patient do not write Rx */}
              {(user?.role === 'DOCTOR' || user?.role === 'PHARMACIST') && (
                <form data-tour="rx-tester" onSubmit={handleMultiRxSubmit} className={`${user?.role === 'DOCTOR' ? 'lg:col-span-3' : 'lg:col-span-2'} rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3`}>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-zinc-900 text-sm">
                      {user?.role === 'DOCTOR' ? 'Write New Prescription' : 'New Prescription & Safety Check'}
                    </span>
                    <div className="flex flex-wrap gap-1.5 text-[11px]">
                      <button type="button" onClick={addRxLine} className="rounded-lg bg-sky-50 border border-sky-200 px-2.5 py-1 font-medium text-sky-700 hover:bg-sky-100">
                        + Add Medicine
                      </button>
                    </div>
                  </div>
                  {(() => {
                    const p = patients.find((x) => x.id === patientId);
                    return (
                      <div className="flex flex-wrap items-center gap-2 text-xs">
                        <select value={patientId} onChange={(e) => setPatientId(e.target.value)} className="rounded-lg border px-2 py-1.5" aria-label="Patient">
                          {patients.map((x) => <option key={x.id} value={x.id}>{x.name} ({x.id})</option>)}
                        </select>
                        {p && <span className="text-zinc-600">Age {p.age ?? '—'} · {p.weight_kg ?? 'no weight'} kg · Allergies: {p.allergies.join(', ') || 'none'} · Current meds: {p.current_meds.join(', ') || 'none'}</span>}
                      </div>
                    );
                  })()}

                  <div className="space-y-2">
                    {rxLines.map((line, idx) => (
                      <div key={idx} className="grid grid-cols-2 gap-2 md:grid-cols-6 items-center">
                        <input value={line.drug_name} onChange={(e) => updateRxLine(idx, 'drug_name', e.target.value)} placeholder="Medicine / Brand" className="col-span-2 rounded-lg border px-2.5 py-1.5 text-xs" required />
                        <input value={line.strength} onChange={(e) => updateRxLine(idx, 'strength', e.target.value)} placeholder="Strength (e.g. 650 mg)" className="rounded-lg border px-2.5 py-1.5 text-xs" />
                        <input type="number" min={1} value={line.frequency_per_day} onChange={(e) => updateRxLine(idx, 'frequency_per_day', Number(e.target.value))} placeholder="Times/day" title="Times per day" className="rounded-lg border px-2.5 py-1.5 text-xs" />
                        <input type="number" min={1} value={line.duration_days} onChange={(e) => updateRxLine(idx, 'duration_days', Number(e.target.value))} placeholder="Days" title="Duration (days)" className="rounded-lg border px-2.5 py-1.5 text-xs" />
                        <div className="flex items-center gap-1">
                          {rxLines.length > 1 && (
                            <button type="button" onClick={() => removeRxLine(idx)} className="rounded border px-2 py-1 text-[11px] text-rose-600 hover:bg-rose-50">
                              Remove
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
                    <input value={allergies} onChange={(e) => setAllergies(e.target.value)} placeholder="Additional allergies (optional)" className="rounded-lg border px-2.5 py-1.5 text-xs" />
                    <input value={currentMeds} onChange={(e) => setCurrentMeds(e.target.value)} placeholder="Additional current medicines (optional)" className="rounded-lg border px-2.5 py-1.5 text-xs" />
                  </div>
                  <button type="submit" className="rounded-lg bg-emerald-600 px-4 py-2 text-xs font-medium text-white hover:bg-emerald-700">
                    Check Safety &amp; Send Prescription
                  </button>
                </form>
              )}
            </div>

            {scanner && user?.role !== 'PATIENT' && (
              <div className="rounded-2xl border border-zinc-200 bg-white p-4 text-xs shadow-sm">
                <div className="mb-2 font-semibold text-zinc-900">Scanner accuracy (measured from your corrections)</div>
                {scanner.has_data ? (
                  <div className="flex flex-wrap gap-2">
                    {Object.entries(scanner.per_field).map(([f, m]) => (
                      <span key={f} className="rounded-lg bg-zinc-50 px-2 py-1">
                        <b>{f}</b> {m.accuracy_pct ?? '–'}% ({m.reviewed}){m.error_rate_when_confident_pct ? ` · ${m.error_rate_when_confident_pct}% wrong when ≥90% sure` : ''}
                      </span>
                    ))}
                  </div>
                ) : (
                  <p className="text-zinc-500">{scanner.scanned_prescriptions} scanned prescriptions so far; accuracy appears once scanned items are reviewed and corrected.</p>
                )}
              </div>
            )}

            {/* Queue Cards */}
            <div className="space-y-4">
              {visibleQueue.map((rx) => (
                <div key={rx.id} className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Pill className="h-4 w-4 text-emerald-600" />
                      <span className="font-semibold text-zinc-900">{rx.id}</span>
                      <span className="text-xs text-zinc-500">
                        Patient {rx.patient_id} · Prescriber {rx.doctor_id} · Age {rx.patient_age ?? 'unknown'} · {rx.patient_weight_kg ?? 'Missing'} kg · KB {rx.kb_version}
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
                          : rx.status === 'PHARMACIST_VERIFIED' || rx.status === 'REVIEW_READY' || rx.status === 'DISPENSED'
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
                      <div className="flex items-center justify-between">
                        <div className="text-xs font-semibold text-sky-900">Correct misread fields — every safety rule re-runs on save{user?.role === 'PHARMACIST' ? '; the prescriber must then confirm' : ''}</div>
                        <button onClick={() => handleAmendRx(rx.id)} className="rounded-lg bg-sky-600 px-3 py-1 text-xs font-medium text-white hover:bg-sky-700">Save &amp; re-check</button>
                      </div>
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
                            {it.food_timing && it.food_timing !== 'Not Specified' && (
                              <span className="ml-1.5 rounded bg-sky-100 px-1.5 py-0.5 text-[10px] font-semibold text-sky-800">
                                {it.food_timing}
                              </span>
                            )}
                            {it.timing_slots && (
                              <span className="ml-1 rounded bg-zinc-200 px-1.5 py-0.5 text-[10px] text-zinc-700">
                                {it.timing_slots}
                              </span>
                            )}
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

                  {/* Clinical Reason / Justification (visible to Patient, Doctor & Pharmacist) */}
                  {(rx.override_notes || rx.pharmacist_notes) && (
                    <div className="rounded-lg border border-sky-200 bg-sky-50 px-3 py-2 text-xs text-sky-900">
                      <strong>Clinical Note / Reason:</strong> {rx.override_notes || rx.pharmacist_notes}
                    </div>
                  )}

                  {/* Role-Gated Action Buttons */}
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                    <div className="flex flex-wrap gap-2">
                      {!['PHARMACIST_VERIFIED', 'REJECTED', 'DISPENSED'].includes(rx.status) && (user?.role === 'DOCTOR' || user?.role === 'PHARMACIST') && (
                        <button onClick={() => startEditRx(rx)} className="rounded-lg border bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100">
                          {editingRxId === rx.id ? 'Cancel Edit' : 'Edit OCR Fields'}
                        </button>
                      )}
                      {rx.status === 'PRESCRIBER_CONFIRMATION_REQUIRED' && user?.role === 'DOCTOR' && (
                        <button onClick={() => handleReviewRx(rx, 'CONFIRMED')} className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-700">
                          Confirm Unclear Instructions (Doctor)
                        </button>
                      )}
                      {rx.status === 'PHARMACIST_VERIFIED' && user?.role === 'PHARMACIST' && (
                        <button onClick={() => handleReviewRx(rx, 'DISPENSED')} className="rounded-lg bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800">
                          Mark dispensed
                        </button>
                      )}
                      {(rx.status === 'NEEDS_PHARMACIST_REVIEW' || rx.status === 'REVIEW_READY') && user?.role === 'PHARMACIST' && (
                        <button onClick={() => handleReviewRx(rx, 'VERIFIED')} className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-700">
                          <CheckCircle2 className="h-3.5 w-3.5" /> Verify &amp; Sign Off (Pharmacist)
                        </button>
                      )}
                      {!['REJECTED', 'DISPENSED'].includes(rx.status) && (user?.role === 'PHARMACIST' || user?.role === 'DOCTOR') && (
                        <button onClick={() => handleReviewRx(rx, 'REJECTED')} className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-700">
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
            {/* Admin-only Add Medicine to Database */}
            {user?.role === 'ADMIN' && (
              <form onSubmit={handleSubmitMedicine} className="rounded-2xl border border-zinc-200 bg-white p-5 shadow-sm space-y-3">
                <div className="flex items-center gap-2 font-semibold text-zinc-900">
                  <Database className="h-4 w-4 text-emerald-600" /> Add New Medicine to Catalogue
                </div>
                <p className="text-xs text-zinc-500">Only Hospital Admin can add new medicines to the verified hospital formulary.</p>
                <div className="rounded-lg border border-dashed border-zinc-300 bg-zinc-50 p-2.5 text-xs space-y-1">
                  <div className="font-medium text-zinc-700">
                    {extractingLabel ? 'Reading medicine label...' : 'Optional: Auto-fill from Packaging Photo'}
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
                <button type="submit" className="w-full rounded-lg bg-zinc-900 px-3 py-2 text-xs font-medium text-white">Add to Medicine Catalogue</button>
              </form>
            )}

            {/* Verified Search + Pending Queue */}
            <div className={`${user?.role === 'ADMIN' ? 'lg:col-span-2' : 'lg:col-span-3'} space-y-4`}>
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
