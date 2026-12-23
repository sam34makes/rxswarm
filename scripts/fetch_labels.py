"""Download one FDA label per drug from openFDA (CC0) and keep only the sections we use."""
import json
import pathlib
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DRUGS = """warfarin apixaban rivaroxaban clopidogrel aspirin ibuprofen naproxen meloxicam celecoxib
lisinopril enalapril losartan valsartan spironolactone hydrochlorothiazide furosemide amlodipine diltiazem
verapamil metoprolol propranolol carvedilol digoxin amiodarone simvastatin atorvastatin rosuvastatin gemfibrozil
metformin glipizide sitagliptin empagliflozin pioglitazone levothyroxine prednisone methotrexate allopurinol
colchicine clarithromycin azithromycin ciprofloxacin levofloxacin amoxicillin doxycycline metronidazole
fluconazole ketoconazole rifampin sulfamethoxazole sertraline fluoxetine citalopram venlafaxine amitriptyline
tramadol oxycodone alprazolam zolpidem lithium carbamazepine phenytoin lamotrigine topiramate valproate
sildenafil nitroglycerin tamsulosin omeprazole pantoprazole famotidine montelukast sumatriptan linezolid
tizanidine""".split()
SECTIONS = ["boxed_warning", "contraindications", "warnings_and_cautions", "warnings", "drug_interactions",
            "pregnancy", "dosage_and_administration", "adverse_reactions",
            "indications_and_usage"]
NO_LABEL = {"aspirin"}  # sold over the counter; the only matches are multi-drug products
API = "https://api.fda.gov/drug/label.json"


def query(q):
    url = f"{API}?{urllib.parse.urlencode({'search': q, 'limit': 8, 'sort': 'effective_time:desc'})}"
    with urllib.request.urlopen(url, timeout=40) as r:
        return json.load(r)["results"]


def fetch(drug):
    if drug in NO_LABEL:
        return {"set_id": None, "effective_time": None, "generic_name": drug.upper(), "route": [], "sections": {}}
    base = f'openfda.generic_name:"{drug}" AND _exists_:drug_interactions AND _exists_:contraindications'
    # Combination products would credit one drug's warnings to another, so they are a last resort.
    for extra in (" AND openfda.route:ORAL AND NOT openfda.generic_name:and", " AND NOT openfda.generic_name:and", ""):
        try:
            results = query(base + extra)
            break
        except urllib.error.HTTPError as e:
            if e.code != 404 or not extra:
                raise
    x = max(results, key=lambda r: ("warnings_and_cautions" in r, "boxed_warning" in r, r["effective_time"], r["set_id"]))
    o = x["openfda"]
    return {"set_id": x["set_id"], "effective_time": x["effective_time"], "generic_name": o["generic_name"][0],
            "route": o.get("route", []),
            "sections": {s: " ".join(" ".join(x[s]).split()) for s in SECTIONS if s in x}}


if __name__ == "__main__":
    def attempt(drug):
        try:
            return drug, fetch(drug), None
        except Exception as e:  # report and continue; one missing label should not lose the rest
            return drug, None, str(e)

    with ThreadPoolExecutor(4) as pool:  # openFDA allows 240 requests a minute without a key
        rows = list(pool.map(attempt, DRUGS))
    out = {d: label for d, label, _ in rows if label}
    failed = [(d, e) for d, _, e in rows if e]
    path = pathlib.Path(__file__).parent.parent / "data" / "labels.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"{len(out)} labels -> {path}; failed: {failed}")
