"""Hand-written drug classes, and the phrases FDA labels use for each class or condition.

FDA class data in openFDA is missing for many drugs (warfarin and sertraline, for example),
so the table is kept here where a pharmacist can read and correct it.
"""
import re

CLASSES = {
    "warfarin": ["anticoagulant"], "apixaban": ["anticoagulant"], "rivaroxaban": ["anticoagulant"],
    "clopidogrel": ["antiplatelet"], "aspirin": ["nsaid", "antiplatelet"],
    "ibuprofen": ["nsaid"], "naproxen": ["nsaid"], "meloxicam": ["nsaid"], "celecoxib": ["nsaid"],
    "lisinopril": ["ace_inhibitor"], "enalapril": ["ace_inhibitor"], "losartan": ["arb"], "valsartan": ["arb"],
    "spironolactone": ["k_sparing_diuretic", "diuretic"], "hydrochlorothiazide": ["thiazide", "diuretic"],
    "furosemide": ["loop_diuretic", "diuretic"], "amlodipine": ["ccb"],
    "diltiazem": ["ccb", "cyp3a4_inhibitor"], "verapamil": ["ccb", "cyp3a4_inhibitor"],
    "metoprolol": ["beta_blocker"], "propranolol": ["beta_blocker"], "carvedilol": ["beta_blocker"],
    "amiodarone": ["qt_prolonging"], "simvastatin": ["statin"], "atorvastatin": ["statin"],
    "rosuvastatin": ["statin"], "gemfibrozil": ["fibrate"], "glipizide": ["sulfonylurea"],
    "clarithromycin": ["macrolide", "strong_cyp3a4_inhibitor", "cyp3a4_inhibitor", "qt_prolonging"],
    "azithromycin": ["macrolide", "qt_prolonging"],
    "ciprofloxacin": ["fluoroquinolone", "cyp1a2_inhibitor", "qt_prolonging"],
    "levofloxacin": ["fluoroquinolone", "qt_prolonging"], "amoxicillin": ["penicillin"],
    "doxycycline": ["tetracycline"], "sulfamethoxazole": ["sulfonamide_antibiotic"],
    "fluconazole": ["azole", "cyp3a4_inhibitor", "cyp2c9_inhibitor", "cyp2c19_inhibitor", "qt_prolonging"],
    "ketoconazole": ["azole", "strong_cyp3a4_inhibitor", "cyp3a4_inhibitor", "qt_prolonging"],
    "rifampin": ["cyp3a4_inducer"],
    "sertraline": ["ssri", "serotonergic"], "citalopram": ["ssri", "serotonergic", "qt_prolonging"],
    "fluoxetine": ["ssri", "serotonergic", "cyp2d6_inhibitor"], "venlafaxine": ["snri", "serotonergic"],
    "amitriptyline": ["tca", "serotonergic"], "linezolid": ["maoi", "serotonergic"],
    "tramadol": ["opioid", "serotonergic", "cns_depressant"], "oxycodone": ["opioid", "cns_depressant"],
    "alprazolam": ["benzodiazepine", "cns_depressant"], "zolpidem": ["sedative_hypnotic", "cns_depressant"],
    "carbamazepine": ["cyp3a4_inducer", "antiepileptic"], "phenytoin": ["cyp3a4_inducer", "antiepileptic"],
    "lamotrigine": ["antiepileptic"], "topiramate": ["antiepileptic"], "valproate": ["antiepileptic"],
    "sildenafil": ["pde5_inhibitor"], "nitroglycerin": ["nitrate"], "tamsulosin": ["alpha_blocker"],
    "omeprazole": ["ppi", "cyp2c19_inhibitor"], "pantoprazole": ["ppi"], "famotidine": ["h2_blocker"],
    "sumatriptan": ["triptan", "serotonergic"], "prednisone": ["corticosteroid"],
}

# Two drugs sharing one of these are flagged as duplicate therapy.
THERAPEUTIC = {"anticoagulant", "nsaid", "ace_inhibitor", "arb", "beta_blocker", "statin", "macrolide",
               "fluoroquinolone", "azole", "ssri", "ppi", "opioid", "ccb"}

# Two drugs sharing one of these add to the same risk, so a label's warning about its own class still applies:
# the citalopram label says to avoid other drugs that prolong the QT interval.
ADDITIVE = {"qt_prolonging", "cns_depressant"}

_CLASS_TERMS = {
    "anticoagulant": r"(?:oral )?anticoagulants?", "antiplatelet": r"anti-?platelets?(?: agents?| drugs?)?|platelet aggregation inhibitors?",
    "nsaid": r"NSAIDs?|non-?steroidal anti-?inflammator(?:y|ies)[a-z ]*",
    "ace_inhibitor": r"ACE[- ]inhibitors?|angiotensin[- ]converting[- ]enzyme (?:\(ACE\) )?inhibitors?",
    "arb": r"ARBs?|angiotensin (?:II )?(?:receptor )?(?:blockers?|antagonists?)|angiotensin II receptor (?:blockers?|antagonists?)",
    "k_sparing_diuretic": r"potassium[- ]sparing diuretics?", "thiazide": r"thiazides?(?: diuretics?)?",
    "loop_diuretic": r"loop diuretics?", "diuretic": r"diuretics?", "ccb": r"calcium[- ]channel (?:blockers?|antagonists?)",
    "beta_blocker": r"beta[- ]?(?:adrenergic )?[- ]?block(?:ers?|ing agents?)",
    "statin": r"statins?|HMG[- ]CoA reductase inhibitors?", "fibrate": r"fibrates?|fibric acid derivatives?",
    "sulfonylurea": r"sulfonylureas?", "macrolide": r"macrolides?(?: antibiotics?)?",
    "fluoroquinolone": r"(?:fluoro)?quinolones?", "penicillin": r"penicillins?", "tetracycline": r"tetracyclines?",
    "sulfonamide_antibiotic": r"sulfonamides?", "azole": r"azole antifungals?|azoles?",
    "strong_cyp3a4_inhibitor": r"strong (?:inhibitors? of (?:CYP ?|cytochrome P450 )3A4?|CYP ?3A4? inhibitors?)",
    "cyp3a4_inhibitor": r"(?<!strong )(?:CYP ?3A4? inhibitors?|inhibitors? of CYP ?3A4?)",
    "cyp1a2_inhibitor": r"CYP ?1A2 inhibitors?", "cyp2c9_inhibitor": r"CYP ?2C9 inhibitors?",
    "cyp2c19_inhibitor": r"CYP ?2C19 inhibitors?", "cyp2d6_inhibitor": r"CYP ?2D6 inhibitors?",
    "cyp3a4_inducer": r"CYP ?3A4? inducers?|inducers? of CYP ?3A4?",
    "qt_prolonging": r"(?:drugs?|agents?|medications?|medicines?)[a-z ,]{0,40} prolong(?:s|ing)? the QTc?(?! interval and which are metabolized)|QTc?(?: interval)?[- ]prolonging",
    "ssri": r"SSRIs?|selective serotonin reuptake inhibitors?", "snri": r"SNRIs?|serotonin[- ]norepinephrine reuptake inhibitors?",
    "tca": r"tricyclic(?: antidepressants?|s)?|TCAs?", "maoi": r"MAOIs?|monoamine oxidase inhibitors?|MAO inhibitors?",
    "serotonergic": r"serotonergic (?:drugs?|agents?|medications?|medicines?)", "opioid": r"opioids?",
    "cns_depressant": r"CNS depressants?|central nervous system depressants?", "benzodiazepine": r"benzodiazepines?",
    "sedative_hypnotic": r"sedative[/ -]*hypnotics?|hypnotics?", "antiepileptic": r"anti-?epileptics?(?: drugs?)?|anticonvulsants?",
    "pde5_inhibitor": r"PDE-?5 inhibitors?|phosphodiesterase[- ](?:type )?5 inhibitors?", "nitrate": r"(?:organic )?nitrates?",
    "alpha_blocker": r"alpha[- ]?(?:adrenergic )?[- ]?block(?:ers?|ing agents?)", "ppi": r"PPIs?|proton[- ]pump inhibitors?",
    "h2_blocker": r"H2[- ](?:receptor )?(?:blockers?|antagonists?)", "triptan": r"triptans?|5-HT1 agonists?",
    "corticosteroid": r"corticosteroids?|glucocorticoids?",
}
CLASS_TERMS = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in _CLASS_TERMS.items()}

_CONDITIONS = {
    "pregnancy": r"pregnan(?:t|cy)|fetal toxicity|fetal harm", "asthma": r"asthma|bronchospas(?:m|tic)",
    "angioedema": r"angioedema", "heart failure": r"heart failure|cardiac failure|ventricular dysfunction",
    "bradycardia": r"bradycardia", "active bleeding": r"(?:active|pathological|major)[a-z ]* bleeding",
    "peptic ulcer": r"peptic ulcers?|gastrointestinal bleeding|GI bleeding",
    "cabg": r"coronary artery bypass graft", "liver disease": r"(?:active )?(?:liver|hepatic) (?:disease|failure|impairment|dysfunction|cirrhosis)|decompensated cirrhosis",
    "hyperkalemia": r"hyperkalemia", "metabolic acidosis": r"metabolic acidosis|ketoacidosis",
    "coronary artery disease": r"coronary artery disease|ischemic (?:heart|coronary)",
    "respiratory depression": r"respiratory depression", "myasthenia gravis": r"myasthenia gravis",
    "anuria": r"anuria",
}
# These drugs have only a combination product's label here, so some of its warnings belong to another ingredient.
OTHER_INGREDIENTS = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in {
    "amlodipine": "olmesartan|hydrochlorothiazide", "hydrochlorothiazide": "olmesartan|amlodipine",
    "empagliflozin": "linagliptin|metformin", "metronidazole": "bismuth|tetracyclines?", "sulfamethoxazole": "trimethoprim",
}.items()}
CONDITIONS = {k: re.compile(rf"(?<!without )\b(?:{v})\b", re.I) for k, v in _CONDITIONS.items()}


def terms_for(drug, use_classes=True):
    """(label, regex) pairs that count as a mention of this drug, most specific first."""
    out = [(drug, re.compile(rf"\b{re.escape(drug)}\b", re.I))]
    if use_classes:
        out += [(c, CLASS_TERMS[c]) for c in CLASSES.get(drug, [])]
    return out
