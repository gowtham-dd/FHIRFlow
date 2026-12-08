"""
SafeRx Universal Medicine Knowledge Base (Master Catalogue + Controlled Contributions).
Separates verified clinical records from PENDING_VERIFICATION user submissions.
"""

import base64
import difflib
import json
import re
import uuid
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage

from config import GEMINI_OCR_MODEL, SAFERX_KB_VERSION, get_db
from llm_provider import get_api_key
import registry

# Verified starter master catalogue (100+ Indian & WHO essential brand/formulation entries)
_SEED_BRANDS = [
    # Paracetamol (distinct strengths & formulations must NOT be treated as interchangeable)
    ("MED-DOLO650", "Dolo", "Paracetamol", "650 mg", 650.0, "Tablet", "oral", "Micro Labs"),
    ("MED-DOLO500", "Dolo", "Paracetamol", "500 mg", 500.0, "Tablet", "oral", "Micro Labs"),
    ("MED-DOLOSYR", "Dolo Syrup", "Paracetamol", "250 mg/5ml", 250.0, "Syrup", "oral", "Micro Labs"),
    ("MED-CROCIN500", "Crocin", "Paracetamol", "500 mg", 500.0, "Tablet", "oral", "GSK"),
    ("MED-CROCIN650", "Crocin Advance", "Paracetamol", "650 mg", 650.0, "Tablet", "oral", "GSK"),
    ("MED-CALPOL500", "Calpol", "Paracetamol", "500 mg", 500.0, "Tablet", "oral", "GSK"),
    ("MED-CALPOLSYR", "Calpol Syrup", "Paracetamol", "250 mg/5ml", 250.0, "Syrup", "oral", "GSK"),
    ("MED-PARA500", "Paracetamol", "Paracetamol", "500 mg", 500.0, "Tablet", "oral", "Generic"),
    ("MED-PARA650", "Paracetamol", "Paracetamol", "650 mg", 650.0, "Tablet", "oral", "Generic"),
    # NSAIDs & Antiplatelets
    ("MED-BRUFEN400", "Brufen", "Ibuprofen", "400 mg", 400.0, "Tablet", "oral", "Abbott"),
    ("MED-BRUFEN200", "Brufen", "Ibuprofen", "200 mg", 200.0, "Tablet", "oral", "Abbott"),
    ("MED-ADVIL200", "Advil", "Ibuprofen", "200 mg", 200.0, "Tablet", "oral", "Pfizer"),
    ("MED-ECOSPR75", "Ecosprin", "Aspirin", "75 mg", 75.0, "Tablet", "oral", "USV"),
    ("MED-ECOSPR150", "Ecosprin", "Aspirin", "150 mg", 150.0, "Tablet", "oral", "USV"),
    ("MED-ECOSPR325", "Ecosprin", "Aspirin", "325 mg", 325.0, "Tablet", "oral", "USV"),
    ("MED-DISPRIN325", "Disprin", "Aspirin", "325 mg", 325.0, "Tablet", "oral", "Reckitt"),
    ("MED-VOVERAN50", "Voveran", "Diclofenac", "50 mg", 50.0, "Tablet", "oral", "Novartis"),
    ("MED-VOVERANSR", "Voveran SR", "Diclofenac", "100 mg", 100.0, "Tablet", "oral", "Novartis"),
    # Antibiotics
    ("MED-AUG625", "Augmentin 625 Duo", "Amoxicillin + Clavulanic Acid", "625 mg", 500.0, "Tablet", "oral", "GSK"),
    ("MED-AUG625B", "Augmentin", "Amoxicillin + Clavulanic Acid", "625 mg", 500.0, "Tablet", "oral", "GSK"),
    ("MED-ENZOFLAM", "Enzoflam", "Diclofenac + Paracetamol + Serratiopeptidase", "50 mg + 325 mg + 15 mg", 50.0, "Tablet", "oral", "Alkem"),
    ("MED-HEXIGEL", "Hexigel", "Chlorhexidine Gluconate", "1%", 10.0, "Gel", "topical", "ICPA"),
    ("MED-HEXIGEL2", "Hexigel gum paint", "Chlorhexidine Gluconate", "1%", 10.0, "Gel", "topical", "ICPA"),
    ("MED-MOX500", "Mox", "Amoxicillin", "500 mg", 500.0, "Capsule", "oral", "Sun Pharma"),
    ("MED-MOX250", "Mox", "Amoxicillin", "250 mg", 250.0, "Capsule", "oral", "Sun Pharma"),
    ("MED-NOVAMOX500", "Novamox", "Amoxicillin", "500 mg", 500.0, "Capsule", "oral", "Cipla"),
    ("MED-AZITH500", "Azithral", "Azithromycin", "500 mg", 500.0, "Tablet", "oral", "Alembic"),
    ("MED-AZEE500", "Azee", "Azithromycin", "500 mg", 500.0, "Tablet", "oral", "Cipla"),
    ("MED-CIPLOX500", "Ciplox", "Ciprofloxacin", "500 mg", 500.0, "Tablet", "oral", "Cipla"),
    ("MED-TAXIM200", "Taxim-O", "Cefixime", "200 mg", 200.0, "Tablet", "oral", "Alkem"),
    ("MED-ZIFI200", "Zifi", "Cefixime", "200 mg", 200.0, "Tablet", "oral", "FDC"),
    # Diabetes
    ("MED-GLY500", "Glycomet", "Metformin", "500 mg", 500.0, "Tablet", "oral", "USV"),
    ("MED-GLY850", "Glycomet", "Metformin", "850 mg", 850.0, "Tablet", "oral", "USV"),
    ("MED-GLY1000", "Glycomet SR", "Metformin", "1000 mg", 1000.0, "Tablet", "oral", "USV"),
    ("MED-AMARYL1", "Amaryl", "Glimepiride", "1 mg", 1.0, "Tablet", "oral", "Sanofi"),
    ("MED-AMARYL2", "Amaryl", "Glimepiride", "2 mg", 2.0, "Tablet", "oral", "Sanofi"),
    # Cardiology & Anticoagulants
    ("MED-ATORVA10", "Atorva", "Atorvastatin", "10 mg", 10.0, "Tablet", "oral", "Zydus"),
    ("MED-ATORVA20", "Atorva", "Atorvastatin", "20 mg", 20.0, "Tablet", "oral", "Zydus"),
    ("MED-STORVAS20", "Storvas", "Atorvastatin", "20 mg", 20.0, "Tablet", "oral", "Sun Pharma"),
    ("MED-AMLONG5", "Amlong", "Amlodipine", "5 mg", 5.0, "Tablet", "oral", "Micro Labs"),
    ("MED-AMLONG10", "Amlong", "Amlodipine", "10 mg", 10.0, "Tablet", "oral", "Micro Labs"),
    ("MED-LOSAR50", "Losar", "Losartan", "50 mg", 50.0, "Tablet", "oral", "Unichem"),
    ("MED-LISTRIL5", "Listril", "Lisinopril", "5 mg", 5.0, "Tablet", "oral", "Torrent"),
    ("MED-WARF5", "Warf", "Warfarin", "5 mg", 5.0, "Tablet", "oral", "Cipla"),
    ("MED-WARF2", "Warf", "Warfarin", "2 mg", 2.0, "Tablet", "oral", "Cipla"),
    ("MED-CLOP75", "Clopilet", "Clopidogrel", "75 mg", 75.0, "Tablet", "oral", "Sun Pharma"),
    ("MED-PLAVIX75", "Plavix", "Clopidogrel", "75 mg", 75.0, "Tablet", "oral", "Sanofi"),
    ("MED-LASIX40", "Lasix", "Furosemide", "40 mg", 40.0, "Tablet", "oral", "Sanofi"),
    ("MED-LANOX25", "Lanoxin", "Digoxin", "0.25 mg", 0.25, "Tablet", "oral", "GSK"),
    # GI & Respiratory
    ("MED-OMEZ20", "Omez", "Omeprazole", "20 mg", 20.0, "Capsule", "oral", "Dr. Reddy's"),
    ("MED-PAN40", "Pan 40", "Pantoprazole", "40 mg", 40.0, "Tablet", "oral", "Alkem"),
    ("MED-PANTOCID40", "Pantocid", "Pantoprazole", "40 mg", 40.0, "Tablet", "oral", "Sun Pharma"),
    ("MED-CETZ10", "Cetzine", "Cetirizine", "10 mg", 10.0, "Tablet", "oral", "GSK"),
    ("MED-ASTH4", "Asthalin", "Salbutamol", "4 mg", 4.0, "Tablet", "oral", "Cipla"),
    ("MED-WYSO10", "Wysolone", "Prednisolone", "10 mg", 10.0, "Tablet", "oral", "Pfizer"),
    # Extended Cleaned Indian Formulary (130+ Total Verified Entries)
    ("MED-DOLO250", "Dolo 250", "Paracetamol", "250 mg/5ml", 250.0, "Syrup", "oral", "Micro Labs"),
    ("MED-COMBIFLAM", "Combiflam", "Ibuprofen + Paracetamol", "400 mg + 325 mg", 400.0, "Tablet", "oral", "Sanofi"),
    ("MED-MEFTAL500", "Meftal Spas", "Mefenamic Acid", "500 mg", 500.0, "Tablet", "oral", "Blue Cross"),
    ("MED-ZERODOLP", "Zerodol-P", "Aceclofenac + Paracetamol", "100 mg + 325 mg", 100.0, "Tablet", "oral", "Ipca"),
    ("MED-ACECLO100", "Zerodol", "Aceclofenac", "100 mg", 100.0, "Tablet", "oral", "Ipca"),
    ("MED-NAPRO500", "Naprosyn", "Naproxen", "500 mg", 500.0, "Tablet", "oral", "RPG Life"),
    ("MED-ETORI90", "Nucoxia 90", "Etoricoxib", "90 mg", 90.0, "Tablet", "oral", "Zydus"),
    ("MED-TRAM50", "Ultracet", "Tramadol + Paracetamol", "37.5 mg + 325 mg", 37.5, "Tablet", "oral", "Janssen"),
    ("MED-AUG375", "Augmentin 375", "Amoxicillin + Clavulanic Acid", "375 mg", 250.0, "Tablet", "oral", "GSK"),
    ("MED-CLAVAM625", "Clavam 625", "Amoxicillin + Clavulanic Acid", "625 mg", 500.0, "Tablet", "oral", "Alkem"),
    ("MED-MOXCV625", "Moxclav 625", "Amoxicillin + Clavulanic Acid", "625 mg", 500.0, "Tablet", "oral", "Sun Pharma"),
    ("MED-AZITH250", "Azithral 250", "Azithromycin", "250 mg", 250.0, "Tablet", "oral", "Alembic"),
    ("MED-AZEE250", "Azee 250", "Azithromycin", "250 mg", 250.0, "Tablet", "oral", "Cipla"),
    ("MED-CEFU500", "Ceftum 500", "Cefuroxime", "500 mg", 500.0, "Tablet", "oral", "GSK"),
    ("MED-CEFU250", "Ceftum 250", "Cefuroxime", "250 mg", 250.0, "Tablet", "oral", "GSK"),
    ("MED-OFLOX200", "Oflox 200", "Ofloxacin", "200 mg", 200.0, "Tablet", "oral", "Cipla"),
    ("MED-ZENFLOX200", "Zenflox 200", "Ofloxacin", "200 mg", 200.0, "Tablet", "oral", "Mankind"),
    ("MED-LEVO500", "Levomac 500", "Levofloxacin", "500 mg", 500.0, "Tablet", "oral", "Macleods"),
    ("MED-DOXY100", "Doxt-SL", "Doxycycline", "100 mg", 100.0, "Capsule", "oral", "Dr. Reddy's"),
    ("MED-METRO400", "Flagyl 400", "Metronidazole", "400 mg", 400.0, "Tablet", "oral", "Abbott"),
    ("MED-ORNI500", "Ornida", "Ornidazole", "500 mg", 500.0, "Tablet", "oral", "Aristo"),
    ("MED-NORFLOX400", "Norflox 400", "Norfloxacin", "400 mg", 400.0, "Tablet", "oral", "Cipla"),
    ("MED-NITRO100", "Nitrofur", "Nitrofurantoin", "100 mg", 100.0, "Capsule", "oral", "Cipla"),
    ("MED-FLUCO150", "Forcan 150", "Fluconazole", "150 mg", 150.0, "Tablet", "oral", "Cipla"),
    ("MED-ALBEN400", "Zentel 400", "Albendazole", "400 mg", 400.0, "Tablet", "oral", "GSK"),
    ("MED-GLYSR500", "Glycomet-SR 500", "Metformin", "500 mg", 500.0, "Tablet", "oral", "USV"),
    ("MED-GLYGP1", "Glycomet-GP 1", "Glimepiride + Metformin", "1 mg + 500 mg", 500.0, "Tablet", "oral", "USV"),
    ("MED-GLYGP2", "Glycomet-GP 2", "Glimepiride + Metformin", "2 mg + 500 mg", 500.0, "Tablet", "oral", "USV"),
    ("MED-JANUMET50", "Janumet 50/500", "Sitagliptin + Metformin", "50 mg + 500 mg", 500.0, "Tablet", "oral", "MSD"),
    ("MED-JALRA50", "Jalra 50", "Vildagliptin", "50 mg", 50.0, "Tablet", "oral", "Novartis"),
    ("MED-TENLI20", "Tenepla 20", "Teneligliptin", "20 mg", 20.0, "Tablet", "oral", "Zydus"),
    ("MED-FORXIGA10", "Forxiga 10", "Dapagliflozin", "10 mg", 10.0, "Tablet", "oral", "AstraZeneca"),
    ("MED-JARDIANCE10", "Jardiance 10", "Empagliflozin", "10 mg", 10.0, "Tablet", "oral", "Boehringer"),
    ("MED-ROSU10", "Rosuvas 10", "Rosuvastatin", "10 mg", 10.0, "Tablet", "oral", "Sun Pharma"),
    ("MED-ROSU20", "Rosuvas 20", "Rosuvastatin", "20 mg", 20.0, "Tablet", "oral", "Sun Pharma"),
    ("MED-TELMA20", "Telma 20", "Telmisartan", "20 mg", 20.0, "Tablet", "oral", "Glenmark"),
    ("MED-TELMA40", "Telma 40", "Telmisartan", "40 mg", 40.0, "Tablet", "oral", "Glenmark"),
    ("MED-TELMA80", "Telma 80", "Telmisartan", "80 mg", 80.0, "Tablet", "oral", "Glenmark"),
    ("MED-TELMAAM", "Telma-AM", "Telmisartan + Amlodipine", "40 mg + 5 mg", 40.0, "Tablet", "oral", "Glenmark"),
    ("MED-OLME20", "Olmesar 20", "Olmesartan", "20 mg", 20.0, "Tablet", "oral", "Macleods"),
    ("MED-OLME40", "Olmesar 40", "Olmesartan", "40 mg", 40.0, "Tablet", "oral", "Macleods"),
    ("MED-METO25", "Metolar XR 25", "Metoprolol", "25 mg", 25.0, "Tablet", "oral", "Cipla"),
    ("MED-METO50", "Metolar XR 50", "Metoprolol", "50 mg", 50.0, "Tablet", "oral", "Cipla"),
    ("MED-CONCOR5", "Concor 5", "Bisoprolol", "5 mg", 5.0, "Tablet", "oral", "Merck"),
    ("MED-NEBI5", "Nebicard 5", "Nebivolol", "5 mg", 5.0, "Tablet", "oral", "Torrent"),
    ("MED-RAMI5", "Cardace 5", "Ramipril", "5 mg", 5.0, "Tablet", "oral", "Sanofi"),
    ("MED-RAMI25", "Cardace 2.5", "Ramipril", "2.5 mg", 2.5, "Tablet", "oral", "Sanofi"),
    ("MED-SPIRON25", "Aldactone 25", "Spironolactone", "25 mg", 25.0, "Tablet", "oral", "RPG Life"),
    ("MED-TORSE10", "Dytor 10", "Torsemide", "10 mg", 10.0, "Tablet", "oral", "Cipla"),
    ("MED-CLOPVAS75", "Clopivas 75", "Clopidogrel", "75 mg", 75.0, "Tablet", "oral", "Cipla"),
    ("MED-RIVA10", "Xarelto 10", "Rivaroxaban", "10 mg", 10.0, "Tablet", "oral", "Bayer"),
    ("MED-APIX5", "Eliquis 5", "Apixaban", "5 mg", 5.0, "Tablet", "oral", "Pfizer"),
    ("MED-RAB20", "Razo 20", "Rabeprazole", "20 mg", 20.0, "Tablet", "oral", "Dr. Reddy's"),
    ("MED-RABDSR", "Razo-D", "Rabeprazole + Domperidone", "20 mg + 30 mg", 20.0, "Capsule", "oral", "Dr. Reddy's"),
    ("MED-PANDSR", "Pan-D", "Pantoprazole + Domperidone", "40 mg + 30 mg", 40.0, "Capsule", "oral", "Alkem"),
    ("MED-ESOME40", "Nexpro 40", "Esomeprazole", "40 mg", 40.0, "Tablet", "oral", "Torrent"),
    ("MED-ONDEM4", "Ondem 4", "Ondansetron", "4 mg", 4.0, "Tablet", "oral", "Alkem"),
    ("MED-DOMSTAL10", "Domstal 10", "Domperidone", "10 mg", 10.0, "Tablet", "oral", "Torrent"),
    ("MED-SUCRAL", "Sucrafil", "Sucralfate", "1000 mg/10ml", 1000.0, "Suspension", "oral", "Fourrts"),
    ("MED-MONTEKLC", "Montair LC", "Montelukast + Levocetirizine", "10 mg + 5 mg", 10.0, "Tablet", "oral", "Cipla"),
    ("MED-LEVOCET5", "1-AL 5", "Levocetirizine", "5 mg", 5.0, "Tablet", "oral", "FDC"),
    ("MED-ALLEGRA120", "Allegra 120", "Fexofenadine", "120 mg", 120.0, "Tablet", "oral", "Sanofi"),
    ("MED-ALLEGRA180", "Allegra 180", "Fexofenadine", "180 mg", 180.0, "Tablet", "oral", "Sanofi"),
    ("MED-FORACORT200", "Foracort 200", "Budesonide + Formoterol", "200 mcg", 0.2, "Inhaler", "inhalation", "Cipla"),
    ("MED-SEROFLO250", "Seroflo 250", "Fluticasone + Salmeterol", "250 mcg", 0.25, "Inhaler", "inhalation", "Cipla"),
    ("MED-DERIPHYLLIN", "Deriphyllin R 150", "Etofylline + Theophylline", "150 mg", 150.0, "Tablet", "oral", "Zydus"),
    ("MED-THYRO25", "Thyronorm 25", "Levothyroxine", "25 mcg", 0.025, "Tablet", "oral", "Abbott"),
    ("MED-THYRO50", "Thyronorm 50", "Levothyroxine", "50 mcg", 0.05, "Tablet", "oral", "Abbott"),
    ("MED-THYRO100", "Thyronorm 100", "Levothyroxine", "100 mcg", 0.1, "Tablet", "oral", "Abbott"),
    ("MED-ELTROX50", "Eltroxin 50", "Levothyroxine", "50 mcg", 0.05, "Tablet", "oral", "GSK"),
    ("MED-SHELCAL500", "Shelcal 500", "Calcium + Vitamin D3", "500 mg", 500.0, "Tablet", "oral", "Torrent"),
    ("MED-NEUROBION", "Neurobion Forte", "Vitamin B Complex", "10 mg", 10.0, "Tablet", "oral", "Procter & Gamble"),
    ("MED-LIMCEE500", "Limcee 500", "Ascorbic Acid", "500 mg", 500.0, "Tablet", "oral", "Abbott"),
    ("MED-FOLVITE5", "Folvite 5", "Folic Acid", "5 mg", 5.0, "Tablet", "oral", "Pfizer"),
    ("MED-AUTRIN", "Autrin", "Ferrous Fumarate + Folic Acid", "300 mg", 300.0, "Capsule", "oral", "Pfizer"),
    ("MED-PREGAB75", "Pregalin 75", "Pregabalin", "75 mg", 75.0, "Capsule", "oral", "Torrent"),
    ("MED-GABAPIN300", "Gabapin 300", "Gabapentin", "300 mg", 300.0, "Capsule", "oral", "Intas"),
    ("MED-LEVET500", "Levera 500", "Levetiracetam", "500 mg", 500.0, "Tablet", "oral", "Intas"),
    ("MED-ESCIT10", "Nexito 10", "Escitalopram", "10 mg", 10.0, "Tablet", "oral", "Sun Pharma"),
    ("MED-ALPRAX05", "Alprax 0.5", "Alprazolam", "0.5 mg", 0.5, "Tablet", "oral", "Torrent"),
    ("MED-CLONOTRIL05", "Clonotril 0.5", "Clonazepam", "0.5 mg", 0.5, "Tablet", "oral", "Torrent"),
    ("MED-BETACAP20", "Betacap 20", "Propranolol", "20 mg", 20.0, "Tablet", "oral", "Sun Pharma"),
    ("MED-VERTIN16", "Vertin 16", "Betahistine", "16 mg", 16.0, "Tablet", "oral", "Abbott"),
    ("MED-STUGERON25", "Stugeron 25", "Cinnarizine", "25 mg", 25.0, "Tablet", "oral", "Janssen"),
    ("MED-SYSTANE", "Systane Ultra", "Polyethylene Glycol", "0.4%", 4.0, "Eye Drops", "ophthalmic", "Alcon"),
    ("MED-MOXIFLOXEYE", "Vigamox", "Moxifloxacin", "0.5%", 5.0, "Eye Drops", "ophthalmic", "Alcon"),
]

_SEED_DOSAGE_RULES = [
    ("Paracetamol", "Tablet", "oral", 4000.0, 60.0, 1, "Use caution in severe hepatic impairment."),
    ("Ibuprofen", "Tablet", "oral", 2400.0, 40.0, 1, "Avoid in severe renal impairment or GI ulcer."),
    ("Aspirin", "Tablet", "oral", 4000.0, 15.0, 0, "Contraindicated in children < 12 yrs (Reye's syndrome risk)."),
    ("Diclofenac", "Tablet", "oral", 150.0, 3.0, 0, "Avoid in renal impairment; high GI/CV risk."),
    ("Amoxicillin", "Capsule", "oral", 3000.0, 90.0, 1, "Adjust interval in severe renal impairment."),
    ("Amoxicillin + Clavulanic Acid", "Tablet", "oral", 2000.0, 45.0, 1, "Check penicillin allergy before dispensing."),
    ("Azithromycin", "Tablet", "oral", 500.0, 10.0, 1, "Monitor QT interval in cardiac patients."),
    ("Ciprofloxacin", "Tablet", "oral", 1500.0, 20.0, 0, "Avoid in pediatric patients unless specifically indicated."),
    ("Cefixime", "Tablet", "oral", 400.0, 8.0, 1, "Adjust dose in renal impairment."),
    ("Metformin", "Tablet", "oral", 2550.0, 35.0, 0, "Contraindicated if eGFR < 30 mL/min."),
    ("Glimepiride", "Tablet", "oral", 8.0, 0.15, 0, "Hypoglycemia risk in elderly or renal impairment."),
    ("Atorvastatin", "Tablet", "oral", 80.0, 1.0, 0, "Monitor liver enzymes."),
    ("Amlodipine", "Tablet", "oral", 10.0, 0.3, 1, "Lower starting dose in elderly/hepatic impairment."),
    ("Losartan", "Tablet", "oral", 100.0, 1.4, 1, "Monitor potassium and renal function."),
    ("Lisinopril", "Tablet", "oral", 40.0, 0.6, 1, "Contraindicated in pregnancy; monitor creatinine."),
    ("Warfarin", "Tablet", "oral", 10.0, 0.2, 0, "Narrow therapeutic index; monitor INR closely."),
    ("Clopidogrel", "Tablet", "oral", 75.0, 1.5, 0, "Avoid strong CYP2C19 inhibitors like Omeprazole."),
    ("Furosemide", "Tablet", "oral", 160.0, 2.0, 1, "Monitor electrolytes (K+) and hydration."),
    ("Digoxin", "Tablet", "oral", 0.5, 0.01, 1, "Narrow therapeutic index; renal dose adjustment required."),
    ("Omeprazole", "Capsule", "oral", 40.0, 1.0, 1, "Interacts with Clopidogrel via CYP2C19."),
    ("Pantoprazole", "Tablet", "oral", 80.0, 1.0, 1, "Preferred PPI with Clopidogrel."),
    ("Cetirizine", "Tablet", "oral", 10.0, 0.25, 1, "Adjust in moderate-severe renal impairment."),
    ("Salbutamol", "Tablet", "oral", 16.0, 0.4, 1, "Monitor tachycardia in cardiac patients."),
    ("Prednisolone", "Tablet", "oral", 60.0, 2.0, 1, "Taper after prolonged therapy."),
    ("Aceclofenac", "Tablet", "oral", 200.0, 4.0, 0, "Avoid in severe renal/hepatic impairment or GI bleed."),
    ("Mefenamic Acid", "Tablet", "oral", 1500.0, 25.0, 0, "Avoid prolonged use > 7 days."),
    ("Cefuroxime", "Tablet", "oral", 1000.0, 30.0, 1, "Adjust in severe renal impairment."),
    ("Levofloxacin", "Tablet", "oral", 750.0, 15.0, 0, "Avoid in pediatric patients; adjust in renal impairment."),
    ("Ofloxacin", "Tablet", "oral", 800.0, 15.0, 0, "Avoid in pediatric patients; monitor QT."),
    ("Doxycycline", "Capsule", "oral", 200.0, 4.0, 0, "Contraindicated in children < 8 yrs and pregnancy."),
    ("Metronidazole", "Tablet", "oral", 2400.0, 35.0, 1, "Avoid alcohol (disulfiram-like reaction)."),
    ("Telmisartan", "Tablet", "oral", 80.0, 1.5, 0, "Contraindicated in pregnancy; monitor potassium."),
    ("Rosuvastatin", "Tablet", "oral", 40.0, 0.5, 0, "Monitor CK/LFTs if myalgia occurs."),
    ("Metoprolol", "Tablet", "oral", 200.0, 2.0, 1, "Do not stop abruptly in CAD."),
    ("Rivaroxaban", "Tablet", "oral", 20.0, 0.4, 0, "Adjust in renal impairment; high bleeding risk."),
    ("Apixaban", "Tablet", "oral", 10.0, 0.2, 0, "High bleeding risk with NSAIDs/antiplatelets."),
    ("Levothyroxine", "Tablet", "oral", 0.3, 0.005, 1, "Take empty stomach; start low in elderly/cardiac."),
    ("Pregabalin", "Capsule", "oral", 600.0, 10.0, 0, "Adjust dose in renal impairment; causes sedation."),
    ("Levetiracetam", "Tablet", "oral", 3000.0, 60.0, 1, "Adjust in renal impairment."),
    ("Escitalopram", "Tablet", "oral", 20.0, 0.3, 0, "Monitor QT prolongation and serotonin syndrome."),
]

_SEED_INTERACTIONS = [
    ("Warfarin", "Aspirin", "HIGH", "Combined anticoagulant + antiplatelet significantly increases severe GI and intracranial bleeding risk."),
    ("Warfarin", "Ibuprofen", "HIGH", "NSAIDs increase bleeding risk and displace Warfarin from plasma proteins."),
    ("Warfarin", "Diclofenac", "HIGH", "Combined anticoagulant + NSAID elevates hemorrhage risk."),
    ("Warfarin", "Aceclofenac", "HIGH", "Combined anticoagulant + NSAID elevates hemorrhage risk."),
    ("Warfarin", "Ciprofloxacin", "HIGH", "Ciprofloxacin inhibits Warfarin metabolism and elevates INR."),
    ("Warfarin", "Metronidazole", "HIGH", "Metronidazole inhibits Warfarin clearance and markedly elevates INR."),
    ("Rivaroxaban", "Aspirin", "HIGH", "Dual anticoagulant + antiplatelet elevates major bleeding risk."),
    ("Apixaban", "Ibuprofen", "HIGH", "NSAID + factor Xa inhibitor significantly raises GI bleeding risk."),
    ("Clopidogrel", "Omeprazole", "MODERATE", "Omeprazole inhibits CYP2C19 bioactivation of Clopidogrel."),
    ("Clopidogrel", "Esomeprazole", "MODERATE", "Esomeprazole inhibits CYP2C19 activation of Clopidogrel."),
    ("Aspirin", "Ibuprofen", "MODERATE", "Ibuprofen may blunt Aspirin cardioprotective effect and raise GI bleed risk."),
    ("Losartan", "Ibuprofen", "MODERATE", "NSAIDs blunt ARB antihypertensive effect and risk acute kidney injury."),
    ("Telmisartan", "Ibuprofen", "MODERATE", "NSAIDs blunt ARB efficacy and increase acute kidney injury risk."),
    ("Telmisartan", "Spironolactone", "HIGH", "ARB + potassium-sparing diuretic risks severe hyperkalemia."),
    ("Lisinopril", "Ibuprofen", "MODERATE", "ACE inhibitor + NSAID increases risk of renal impairment."),
    ("Ramipril", "Spironolactone", "HIGH", "ACE inhibitor + potassium-sparing diuretic risks severe hyperkalemia."),
    ("Furosemide", "Digoxin", "HIGH", "Loop diuretic-induced hypokalemia precipitates Digoxin toxicity."),
    ("Metformin", "Ciprofloxacin", "MODERATE", "Fluoroquinolones can cause dysglycemia when combined with Metformin."),
    ("Metformin", "Levofloxacin", "MODERATE", "Fluoroquinolones can cause hypo/hyperglycemia with Metformin."),
    ("Prednisolone", "Ibuprofen", "MODERATE", "Corticosteroid + NSAID increases risk of peptic ulceration and GI bleed."),
    ("Escitalopram", "Tramadol", "HIGH", "SSRI + Tramadol increases risk of serotonin syndrome and seizures."),
]


def ensure_medicine_kb_seeded() -> None:
    conn = get_db()
    try:
        conn.executemany(
            """
            INSERT OR IGNORE INTO medicine_brands
            (id, brand_name, generic_name, strength, strength_mg, formulation, route, manufacturer, source, status, kb_version)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Approved Master Catalogue', 'VERIFIED', ?)
            """,
            [(*row, SAFERX_KB_VERSION) for row in _SEED_BRANDS],
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO dosage_rules
            (generic_name, formulation, route, max_daily_mg_adult, max_daily_mg_per_kg, pediatric_allowed, renal_caution, kb_version)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [(*row, SAFERX_KB_VERSION) for row in _SEED_DOSAGE_RULES],
        )
        int_cnt = conn.execute("SELECT COUNT(*) FROM medicine_interactions").fetchone()[0]
        if int_cnt < len(_SEED_INTERACTIONS):
            conn.execute("DELETE FROM medicine_interactions")
            conn.executemany(
                """
                INSERT INTO medicine_interactions (drug_a, drug_b, severity, reason, kb_version)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(*row, SAFERX_KB_VERSION) for row in _SEED_INTERACTIONS],
            )
        conn.commit()
    finally:
        conn.close()


def extract_medicine_label_with_gemini(image_bytes: bytes, mime_type: str = "image/png") -> Dict[str, Any]:
    """
    Use LangChain ChatGoogleGenerativeAI (gemini-3.8-flash) multimodal to extract
    brand_name, generic_name, strength, formulation, route, and manufacturer from
    medicine packaging/strip photos. Never auto-approves into the verified KB.
    """
    api_key = get_api_key()
    if api_key and image_bytes:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=GEMINI_OCR_MODEL,
                temperature=0.0,
                api_key=api_key,
                max_retries=2,
            )
            b64_img = base64.b64encode(image_bytes).decode("ascii")
            prompt = (
                "Extract medicine packaging label details from this image. "
                "Return ONLY valid JSON with keys: brand_name, generic_name, strength, "
                "strength_mg (number), formulation (e.g. Tablet/Capsule/Syrup), "
                "route (e.g. oral), manufacturer, confidence (0.0-1.0)."
            )
            msg = HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_img}"}},
                ]
            )
            res = llm.invoke([msg])
            content = res.content if isinstance(res.content, str) else str(res.content)
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                return {
                    "brand_name": str(parsed.get("brand_name", "Unknown Brand")).strip(),
                    "generic_name": str(parsed.get("generic_name", "Unknown Generic")).strip(),
                    "strength": str(parsed.get("strength", "")).strip(),
                    "strength_mg": float(parsed.get("strength_mg") or 0.0),
                    "formulation": str(parsed.get("formulation", "Tablet")).strip(),
                    "route": str(parsed.get("route", "oral")).strip(),
                    "manufacturer": str(parsed.get("manufacturer", "Unknown")).strip(),
                    "confidence": float(parsed.get("confidence") or 0.5),
                    "extraction_model": GEMINI_OCR_MODEL,
                }
        except Exception:
            pass

    return {
        "brand_name": "Pending-Label-Scan",
        "generic_name": "Verify Composition",
        "strength": "0 mg",
        "strength_mg": 0.0,
        "formulation": "Tablet",
        "route": "oral",
        "manufacturer": "Offline Fallback",
        "confidence": 0.40,
        "extraction_model": "offline-fallback",
    }


def search_verified_medicines(query: str = "", limit: int = 30) -> List[Dict[str, Any]]:
    ensure_medicine_kb_seeded()
    conn = get_db()
    try:
        q = f"%{(query or '').strip()}%"
        rows = conn.execute(
            """
            SELECT * FROM medicine_brands
            WHERE status = 'VERIFIED'
              AND (brand_name LIKE ? OR generic_name LIKE ? OR strength LIKE ? OR formulation LIKE ?)
            ORDER BY brand_name ASC, strength_mg ASC
            LIMIT ?
            """,
            (q, q, q, q, limit),
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def _norm(s: str) -> str:
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def resolve_medicine_line(
    drug_name: str,
    strength: str = "",
    formulation: str = "",
) -> Dict[str, Any]:
    """
    Resolve a prescribed brand/generic against VERIFIED records only.
    Distinguishes exact (brand + strength + formulation) from ambiguous matches.
    """
    ensure_medicine_kb_seeded()
    conn = get_db()
    try:
        verified = conn.execute("SELECT * FROM medicine_brands WHERE status = 'VERIFIED'").fetchall()
    finally:
        conn.close()

    q_name = _norm(drug_name)
    q_strength = _norm(strength)
    q_form = _norm(formulation)

    name_matches = [
        dict(r)
        for r in verified
        if _norm(r["brand_name"]) == q_name or _norm(r["generic_name"]) == q_name
    ]

    fuzzy_from = None
    if not name_matches:
        # Fuzzy fallback on brand/generic names. NEVER silent: look-alike drug names are a known
        # error source, so the caller gets fuzzy_match=True and must ask the prescriber to confirm.
        all_names = {_norm(r["brand_name"]): r["brand_name"] for r in verified}
        all_names.update({_norm(r["generic_name"]): r["generic_name"] for r in verified})
        close = difflib.get_close_matches(q_name, list(all_names.keys()), n=1, cutoff=0.78)
        if close:
            fuzzy_from = drug_name
            name_matches = [
                dict(r)
                for r in verified
                if _norm(r["brand_name"]) == close[0] or _norm(r["generic_name"]) == close[0]
            ]

    if not name_matches:
        return {
            "resolved": False,
            "ambiguous": False,
            "match": None,
            "alternatives": [],
            "reason": f"'{drug_name}' not found in verified master catalogue.",
        }

    # Filter by exact strength and formulation when provided
    exact = name_matches
    if q_strength:
        by_str = [m for m in exact if _norm(m["strength"]) == q_strength or q_strength in _norm(m["strength"])]
        if by_str:
            exact = by_str
        else:
            return {
                "resolved": False,
                "ambiguous": True,
                "match": None,
                "alternatives": name_matches[:5],
                "reason": f"Strength '{strength}' did not match available {drug_name} entries.",
            }

    if q_form:
        by_form = [m for m in exact if _norm(m["formulation"]) == q_form]
        if by_form:
            exact = by_form

    if len(exact) > 1 and not q_strength:
        return {
            "resolved": False,
            "ambiguous": True,
            "match": None,
            "alternatives": exact[:5],
            "reason": f"Multiple strengths/formulations exist for '{drug_name}' (e.g. {', '.join(m['strength'] + ' ' + m['formulation'] for m in exact[:3])}).",
        }

    chosen = exact[0]
    if fuzzy_from:
        return {
            "resolved": True,
            "ambiguous": False,
            "fuzzy_match": True,
            "match": chosen,
            "alternatives": [],
            "reason": f"'{fuzzy_from}' is not in the catalogue; closest name is '{chosen['brand_name']}' "
                      f"({chosen['generic_name']}). Prescriber must confirm this is the intended drug.",
        }
    return {
        "resolved": True,
        "ambiguous": False,
        "fuzzy_match": False,
        "match": chosen,
        "alternatives": [],
        "reason": "Exact verified catalogue match",
    }


def submit_new_medicine(
    brand_name: str,
    generic_name: str,
    strength: str,
    strength_mg: float,
    formulation: str,
    route: str,
    manufacturer: str,
    submitted_by: str,
    submitted_role: str,
) -> Dict[str, Any]:
    """
    Controlled Add-Medicine Workflow:
    Saves new entry as PENDING_VERIFICATION. Never enters trusted safety catalogue until verified.
    """
    ensure_medicine_kb_seeded()
    conn = get_db()
    try:
        dup = conn.execute(
            """
            SELECT id, status FROM medicine_brands
            WHERE lower(brand_name) = lower(?) AND lower(strength) = lower(?) AND lower(formulation) = lower(?)
            """,
            (brand_name.strip(), strength.strip(), formulation.strip()),
        ).fetchone()
        if dup:
            return {
                "duplicate": True,
                "id": dup["id"],
                "status": dup["status"],
                "message": f"Medicine already exists in catalogue with status {dup['status']}.",
            }

        med_id = f"MED-{uuid.uuid4().hex[:8].upper()}"
        conn.execute(
            """
            INSERT INTO medicine_brands
            (id, brand_name, generic_name, strength, strength_mg, formulation, route, manufacturer, source, status, submitted_by, verified_by, kb_version)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'User Submission', 'PENDING_VERIFICATION', ?, NULL, ?)
            """,
            (med_id, brand_name.strip(), generic_name.strip(), strength.strip(), float(strength_mg), formulation.strip(), route.strip(), manufacturer.strip(), submitted_by, SAFERX_KB_VERSION),
        )
        conn.execute(
            "INSERT INTO medicine_change_log (medicine_id, action, actor_id, actor_role, notes) VALUES (?, 'SUBMITTED', ?, ?, ?)",
            (med_id, submitted_by, submitted_role.upper(), f"Submitted {brand_name} ({generic_name} {strength} {formulation})"),
        )
        conn.commit()
    finally:
        conn.close()

    registry.log_audit_event(
        agent_id=submitted_by,
        role=submitted_role.upper(),
        action="MEDICINE_SUBMITTED",
        target_resource=f"MedicationKnowledge/{med_id}",
        status="PENDING",
        reasoning=f"Submitted {brand_name} {strength} {formulation} for pharmacist verification",
    )
    return {
        "duplicate": False,
        "id": med_id,
        "brand_name": brand_name,
        "generic_name": generic_name,
        "strength": strength,
        "formulation": formulation,
        "status": "PENDING_VERIFICATION",
    }


def list_pending_medicines() -> List[Dict[str, Any]]:
    ensure_medicine_kb_seeded()
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM medicine_brands WHERE status = 'PENDING_VERIFICATION' ORDER BY created_at DESC"
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def verify_new_medicine(
    med_id: str,
    actor_id: str,
    actor_role: str,
    decision: str,
    notes: str = "",
) -> Dict[str, Any]:
    """Only PHARMACIST or ADMIN may promote a PENDING_VERIFICATION medicine to VERIFIED."""
    if actor_role.upper() not in {"PHARMACIST", "ADMIN"}:
        raise PermissionError("Only Pharmacist or Admin can verify catalogue medicines.")
    norm = decision.upper()
    if norm not in {"VERIFIED", "REJECTED"}:
        raise ValueError("Decision must be VERIFIED or REJECTED")

    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM medicine_brands WHERE id = ?", (med_id,)).fetchone()
        if not row:
            raise ValueError(f"Medicine {med_id} not found")
        if row["status"] != "PENDING_VERIFICATION":
            raise ValueError(f"Medicine is already {row['status']}")
        if row["submitted_by"] == actor_id:
            raise PermissionError("A second person must verify a medicine you submitted (four-eyes rule).")
        conn.execute(
            "UPDATE medicine_brands SET status = ?, verified_by = ? WHERE id = ?",
            (norm, actor_id, med_id),
        )
        conn.execute(
            "INSERT INTO medicine_change_log (medicine_id, action, actor_id, actor_role, notes) VALUES (?, ?, ?, ?, ?)",
            (med_id, norm, actor_id, actor_role.upper(), notes or f"Catalogue {norm}"),
        )
        conn.commit()
    finally:
        conn.close()

    registry.log_audit_event(
        agent_id=actor_id,
        role=actor_role.upper(),
        action="MEDICINE_CATALOGUE_VERIFIED",
        target_resource=f"MedicationKnowledge/{med_id}",
        status="SUCCESS",
        reasoning=f"{norm}: {notes or 'Reviewed by pharmacist'}",
    )
    return {"id": med_id, "status": norm, "verified_by": actor_id}


def check_interactions_for_generics(generics: List[str]) -> Dict[str, Any]:
    """
    Deterministic interaction lookup. Distinguishes:
    - INTERACTION_FOUND
    - NO_KNOWN_INTERACTION_IN_CHECKED_DATABASE
    - INTERACTION_DATA_UNAVAILABLE
    """
    ensure_medicine_kb_seeded()
    # Expand combo generics like "Amoxicillin + Clavulanic Acid"
    expanded: List[str] = []
    for g in generics:
        for part in (g or "").split("+"):
            clean = part.strip()
            if clean and clean not in expanded:
                expanded.append(clean)

    if len(expanded) < 2:
        return {
            "interaction_status": "NO_KNOWN_INTERACTION_IN_CHECKED_DATABASE",
            "flags": [],
            "kb_version": SAFERX_KB_VERSION,
        }

    conn = get_db()
    try:
        rows = conn.execute("SELECT * FROM medicine_interactions").fetchall()
    finally:
        conn.close()

    if not rows:
        return {
            "interaction_status": "INTERACTION_DATA_UNAVAILABLE",
            "flags": [],
            "kb_version": SAFERX_KB_VERSION,
        }

    flags = []
    seen = set()
    for i in range(len(expanded)):
        for j in range(i + 1, len(expanded)):
            a, b = expanded[i], expanded[j]
            key = tuple(sorted([a.lower(), b.lower()]))
            if key in seen:
                continue
            seen.add(key)
            for inter in rows:
                if {inter["drug_a"].lower(), inter["drug_b"].lower()} == {a.lower(), b.lower()}:
                    flags.append(
                        {
                            "type": "DRUG_INTERACTION",
                            "severity": inter["severity"],
                            "drug": f"{a} + {b}",
                            "detail": inter["reason"],
                        }
                    )

    status_str = "INTERACTION_FOUND" if flags else "NO_KNOWN_INTERACTION_IN_CHECKED_DATABASE"
    return {
        "interaction_status": status_str,
        "flags": flags,
        "kb_version": SAFERX_KB_VERSION,
    }

