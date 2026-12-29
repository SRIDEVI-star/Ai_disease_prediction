from flask import Flask, render_template, request, jsonify
import numpy as np, pickle, os, json

app = Flask(__name__)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# ── Load models ────────────────────────────────────────────────────────────────
def load_models():
    try:
        def lp(name):
            with open(os.path.join(MODELS_DIR, name), 'rb') as f:
                return pickle.load(f)
        nb      = lp('naive_bayes.pkl')
        dt      = lp('decision_tree.pkl')
        rf      = lp('random_forest.pkl')
        voting  = lp('voting_classifier.pkl')
        le      = lp('label_encoder.pkl')
        cols    = lp('symptom_columns.pkl')
        print("Models loaded.")
        return nb, dt, rf, voting, le, cols
    except FileNotFoundError:
        raise RuntimeError("Run 'python train.py' first.")

NB, DT, RF, VOTING, LE, SYMPTOM_COLS = load_models()

# ── Disease info database ──────────────────────────────────────────────────────
DISEASE_INFO = {
    "Fungal infection": {
        "description": "A fungal infection caused by various types of fungi affecting the skin, nails, or internal organs.",
        "precautions": ["Keep the affected area clean and dry", "Avoid sharing personal items", "Wear breathable clothing", "Use antifungal medication as prescribed"],
        "severity": "mild"
    },
    "Allergy": {
        "description": "An immune system reaction to a foreign substance that is not typically harmful to the body.",
        "precautions": ["Identify and avoid allergens", "Carry antihistamines", "Wear a medical alert bracelet", "Consult an allergist"],
        "severity": "mild"
    },
    "GERD": {
        "description": "Gastroesophageal Reflux Disease — a chronic digestive condition where stomach acid flows back into the esophagus.",
        "precautions": ["Avoid spicy and fatty foods", "Eat smaller meals", "Do not lie down immediately after eating", "Elevate head while sleeping"],
        "severity": "moderate"
    },
    "Chronic cholestasis": {
        "description": "A liver condition where bile flow is reduced or blocked, leading to bile buildup in the liver.",
        "precautions": ["Avoid alcohol", "Follow a low-fat diet", "Take prescribed medications", "Regular liver function tests"],
        "severity": "severe"
    },
    "Drug Reaction": {
        "description": "An adverse reaction of the body to a medication, ranging from mild rashes to severe anaphylaxis.",
        "precautions": ["Discontinue the offending drug immediately", "Consult a doctor", "Keep a list of drug allergies", "Seek emergency care if severe"],
        "severity": "moderate"
    },
    "Peptic ulcer diseae": {
        "description": "Open sores that develop on the inner lining of the stomach and small intestine.",
        "precautions": ["Avoid NSAIDs and aspirin", "Quit smoking", "Reduce alcohol", "Take prescribed antacids or antibiotics"],
        "severity": "moderate"
    },
    "AIDS": {
        "description": "Acquired Immunodeficiency Syndrome — a chronic, life-threatening condition caused by HIV that damages the immune system.",
        "precautions": ["Take antiretroviral therapy (ART) as prescribed", "Avoid unprotected sex", "Do not share needles", "Regular CD4 count monitoring"],
        "severity": "severe"
    },
    "Diabetes": {
        "description": "A metabolic disease causing high blood sugar due to insufficient insulin production or resistance.",
        "precautions": ["Monitor blood sugar regularly", "Follow a healthy diet", "Exercise regularly", "Take prescribed insulin or medication"],
        "severity": "moderate"
    },
    "Gastroenteritis": {
        "description": "Inflammation of the stomach and intestines, typically resulting from bacterial or viral infection.",
        "precautions": ["Stay hydrated with ORS", "Eat bland food (BRAT diet)", "Wash hands frequently", "Avoid dairy until recovered"],
        "severity": "mild"
    },
    "Bronchial Asthma": {
        "description": "A condition in which airways narrow, swell and produce extra mucus, making breathing difficult.",
        "precautions": ["Use inhalers as prescribed", "Avoid triggers like dust and smoke", "Monitor peak flow", "Have an action plan ready"],
        "severity": "moderate"
    },
    "Hypertension": {
        "description": "High blood pressure — a condition where the long-term force of blood against artery walls is high enough to cause health problems.",
        "precautions": ["Reduce salt intake", "Exercise regularly", "Monitor blood pressure at home", "Take antihypertensive medications"],
        "severity": "moderate"
    },
    "Migraine": {
        "description": "A neurological condition characterized by intense, debilitating headaches often accompanied by nausea and light sensitivity.",
        "precautions": ["Identify and avoid triggers", "Rest in a dark quiet room", "Stay hydrated", "Take prescribed pain relievers early"],
        "severity": "moderate"
    },
    "Cervical spondylosis": {
        "description": "Age-related wear and tear affecting the spinal disks in the neck.",
        "precautions": ["Do neck exercises", "Use ergonomic furniture", "Apply heat or cold packs", "Physical therapy"],
        "severity": "mild"
    },
    "Paralysis (brain hemorrhage)": {
        "description": "Loss of muscle function in part of the body, caused by bleeding in or around the brain.",
        "precautions": ["Seek emergency care immediately", "Control blood pressure", "Rehabilitation therapy", "Avoid blood thinners without medical advice"],
        "severity": "severe"
    },
    "Jaundice": {
        "description": "A condition causing yellowing of the skin and whites of the eyes due to high bilirubin levels.",
        "precautions": ["Rest and stay hydrated", "Avoid alcohol completely", "Eat light easily digestible food", "Consult a doctor for underlying cause"],
        "severity": "moderate"
    },
    "Malaria": {
        "description": "A life-threatening disease caused by Plasmodium parasites transmitted through infected mosquito bites.",
        "precautions": ["Take antimalarial medication", "Use mosquito repellents and nets", "Wear long-sleeved clothing", "Eliminate standing water nearby"],
        "severity": "severe"
    },
    "Chicken pox": {
        "description": "A highly contagious viral infection causing an itchy blister-like rash on the skin.",
        "precautions": ["Isolate to prevent spread", "Avoid scratching blisters", "Apply calamine lotion", "Get vaccinated if not yet infected"],
        "severity": "mild"
    },
    "Dengue": {
        "description": "A mosquito-borne viral infection causing high fever, severe headache, and joint pain.",
        "precautions": ["Use mosquito repellent", "Stay hydrated", "Monitor platelet count", "Seek hospitalization if severe"],
        "severity": "severe"
    },
    "Typhoid": {
        "description": "A bacterial infection caused by Salmonella typhi, spread through contaminated food and water.",
        "precautions": ["Drink purified water only", "Eat freshly cooked food", "Maintain hand hygiene", "Take prescribed antibiotics"],
        "severity": "severe"
    },
    "Hepatitis A": {
        "description": "A highly contagious liver infection caused by the Hepatitis A virus, spread through contaminated food or water.",
        "precautions": ["Get vaccinated", "Avoid raw or undercooked food", "Practice good hand hygiene", "Rest and stay hydrated"],
        "severity": "moderate"
    },
    "Hepatitis B": {
        "description": "A serious liver infection caused by the Hepatitis B virus, spread through blood and body fluids.",
        "precautions": ["Get vaccinated", "Avoid sharing needles or personal items", "Practice safe sex", "Regular liver monitoring"],
        "severity": "severe"
    },
    "Hepatitis C": {
        "description": "A viral infection that causes liver inflammation, spread primarily through blood-to-blood contact.",
        "precautions": ["Avoid sharing needles", "Practice safe sex", "Take prescribed antiviral medications", "Regular liver function tests"],
        "severity": "severe"
    },
    "Hepatitis D": {
        "description": "A serious liver disease caused by the Hepatitis D virus, which only affects people with Hepatitis B.",
        "precautions": ["Get Hepatitis B vaccine", "Avoid sharing needles", "Practice safe sex", "Regular medical monitoring"],
        "severity": "severe"
    },
    "Hepatitis E": {
        "description": "A liver disease caused by the Hepatitis E virus, usually spread through contaminated water.",
        "precautions": ["Drink clean safe water", "Avoid raw pork or game meat", "Practice good sanitation", "Pregnant women should be extra cautious"],
        "severity": "moderate"
    },
    "Alcoholic hepatitis": {
        "description": "Inflammation of the liver caused by drinking too much alcohol over a long period.",
        "precautions": ["Stop drinking alcohol completely", "Eat a nutritious diet", "Take prescribed medications", "Regular liver check-ups"],
        "severity": "severe"
    },
    "Tuberculosis": {
        "description": "A potentially serious infectious disease that mainly affects the lungs, caused by Mycobacterium tuberculosis.",
        "precautions": ["Complete the full course of antibiotics", "Cover mouth when coughing", "Ensure good ventilation", "Isolate until non-infectious"],
        "severity": "severe"
    },
    "Common Cold": {
        "description": "A viral infectious disease of the upper respiratory tract that primarily affects the nose and throat.",
        "precautions": ["Rest and stay hydrated", "Wash hands frequently", "Avoid close contact with others", "Use saline nasal spray"],
        "severity": "mild"
    },
    "Pneumonia": {
        "description": "An infection that inflames the air sacs in one or both lungs, which may fill with fluid.",
        "precautions": ["Get vaccinated (pneumococcal vaccine)", "Rest completely", "Take prescribed antibiotics", "Stay hydrated"],
        "severity": "severe"
    },
    "Dimorphic hemmorhoids(piles)": {
        "description": "Swollen veins in the lowest part of the rectum and anus causing discomfort and bleeding.",
        "precautions": ["Eat high-fiber diet", "Stay hydrated", "Avoid straining during bowel movements", "Use sitz baths for relief"],
        "severity": "mild"
    },
    "Heart attack": {
        "description": "A medical emergency where blood flow to part of the heart is blocked, causing heart muscle damage.",
        "precautions": ["Call emergency services immediately", "Chew aspirin if not allergic", "Stay calm and rest", "Do not drive yourself to hospital"],
        "severity": "severe"
    },
    "Varicose veins": {
        "description": "Enlarged, twisted veins usually occurring in the legs due to weakened or damaged vein valves.",
        "precautions": ["Exercise regularly", "Elevate legs when resting", "Avoid standing for long periods", "Wear compression stockings"],
        "severity": "mild"
    },
    "Hypothyroidism": {
        "description": "A condition in which the thyroid gland does not produce enough thyroid hormone.",
        "precautions": ["Take prescribed thyroid medication daily", "Monitor TSH levels regularly", "Eat iodine-rich foods", "Avoid goitrogens in excess"],
        "severity": "moderate"
    },
    "Hyperthyroidism": {
        "description": "A condition in which the thyroid gland produces too much thyroid hormone.",
        "precautions": ["Take antithyroid medications", "Avoid iodine-rich foods", "Regular thyroid function tests", "Manage stress"],
        "severity": "moderate"
    },
    "Hypoglycemia": {
        "description": "A condition characterized by abnormally low blood sugar (glucose) levels.",
        "precautions": ["Eat regular small meals", "Carry fast-acting glucose (glucose tablets)", "Monitor blood sugar regularly", "Avoid skipping meals"],
        "severity": "moderate"
    },
    "Osteoarthritis": {
        "description": "A degenerative joint disease that occurs when the protective cartilage on the ends of bones wears down.",
        "precautions": ["Exercise gently (swimming, walking)", "Maintain healthy weight", "Use heat/cold therapy", "Take prescribed pain relievers"],
        "severity": "mild"
    },
    "Arthritis": {
        "description": "Inflammation of one or more joints causing pain and stiffness, with many types including rheumatoid and osteoarthritis.",
        "precautions": ["Stay physically active", "Protect joints during activities", "Take anti-inflammatory medications", "Physical therapy"],
        "severity": "moderate"
    },
    "(vertigo) Paroymsal  Positional Vertigo": {
        "description": "A condition characterized by brief episodes of mild to intense dizziness triggered by head position changes.",
        "precautions": ["Perform Epley maneuver", "Move slowly when changing positions", "Avoid triggers", "Consult a physiotherapist"],
        "severity": "mild"
    },
    "Acne": {
        "description": "A skin condition that occurs when hair follicles become plugged with oil and dead skin cells.",
        "precautions": ["Wash face twice daily", "Avoid touching face", "Use non-comedogenic products", "Apply prescribed topical treatments"],
        "severity": "mild"
    },
    "Urinary tract infection": {
        "description": "An infection in any part of the urinary system — kidneys, bladder, ureters and urethra.",
        "precautions": ["Drink plenty of water", "Urinate after sexual activity", "Wipe front to back", "Take prescribed antibiotics"],
        "severity": "moderate"
    },
    "Psoriasis": {
        "description": "A skin disease that causes red, itchy scaly patches on the skin, driven by an overactive immune system.",
        "precautions": ["Moisturize skin regularly", "Avoid triggers (stress, smoking)", "Use prescribed topical treatments", "Get moderate sun exposure"],
        "severity": "moderate"
    },
    "Impetigo": {
        "description": "A highly contagious bacterial skin infection causing red sores that rupture and form honey-colored crusts.",
        "precautions": ["Keep the area clean", "Apply antibiotic ointment", "Avoid touching or scratching", "Wash bedding and clothing frequently"],
        "severity": "mild"
    }
}

# Severity colours for UI
SEVERITY_COLOR = {
    "mild":     {"bg": "#e8f5e9", "border": "#a5d6a7", "text": "#2e7d32", "label": "Mild"},
    "moderate": {"bg": "#fff8e1", "border": "#ffe082", "text": "#f57f17", "label": "Moderate"},
    "severe":   {"bg": "#ffebee", "border": "#ef9a9a", "text": "#c62828", "label": "Severe"},
}

HIGH_SEVERITY_DISEASES = {d for d, v in DISEASE_INFO.items() if v['severity'] == 'severe'}
MIN_SYMPTOMS   = 3
CONF_THRESHOLD = 40

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/stats')
def stats_page():
    return render_template('stats.html')

@app.route('/api/stats')
def api_stats():
    path = os.path.join(MODELS_DIR, 'stats.json')
    with open(path) as f:
        return jsonify(json.load(f))

@app.route('/symptoms')
def get_symptoms():
    query   = request.args.get('q', '').lower().replace(' ', '_')
    matches = [s.replace('_', ' ').title() for s in SYMPTOM_COLS if query in s.lower()]
    return jsonify(matches[:10])

@app.route('/predict', methods=['POST'])
def predict():
    data     = request.get_json()
    selected = data.get('symptoms', [])

    if not selected:
        return jsonify({'error': 'No symptoms provided. Please enter at least 3 symptoms.'}), 400
    if len(selected) < MIN_SYMPTOMS:
        return jsonify({'error': f'Please enter at least {MIN_SYMPTOMS} symptoms for a safe and accurate prediction.'}), 400

    input_vec = np.zeros(len(SYMPTOM_COLS))
    matched   = 0
    for sym in selected:
        key = sym.lower().replace(' ', '_')
        if key in SYMPTOM_COLS:
            input_vec[SYMPTOM_COLS.index(key)] = 1
            matched += 1

    if matched == 0:
        return jsonify({'error': 'None of the symptoms were recognised. Please use the dropdown suggestions.'}), 400

    vec = input_vec.reshape(1, -1)

    nb_pred  = LE.inverse_transform(NB.predict(vec))[0]
    dt_pred  = LE.inverse_transform(DT.predict(vec))[0]
    rf_pred  = LE.inverse_transform(RF.predict(vec))[0]
    vc_pred  = LE.inverse_transform(VOTING.predict(vec))[0]

    nb_conf  = round(float(np.max(NB.predict_proba(vec)))     * 100, 2)
    dt_conf  = round(float(np.max(DT.predict_proba(vec)))     * 100, 2)
    rf_conf  = round(float(np.max(RF.predict_proba(vec)))     * 100, 2)
    vc_conf  = round(float(np.max(VOTING.predict_proba(vec))) * 100, 2)

    # Voting classifier is always the final answer
    final      = vc_pred
    final_conf = vc_conf

    warning = None
    low_info = len(selected) < 5
    if final in HIGH_SEVERITY_DISEASES and low_info:
        warning = (f"The model detected a possible match for '{final}', but only "
                   f"{len(selected)} symptom(s) were provided. Please add more symptoms for a reliable result.")
        final      = "Insufficient symptoms for safe prediction"
        final_conf = 0
    elif final_conf < CONF_THRESHOLD:
        warning = (f"Confidence is low ({final_conf}%). The entered symptoms may match multiple "
                   f"conditions. Please add more specific symptoms.")

    # Disease info
    info = DISEASE_INFO.get(final)
    sev  = SEVERITY_COLOR.get(info['severity'] if info else 'mild', SEVERITY_COLOR['mild'])

    return jsonify({
        'naive_bayes':        {'disease': nb_pred, 'confidence': nb_conf},
        'decision_tree':      {'disease': dt_pred, 'confidence': dt_conf},
        'random_forest':      {'disease': rf_pred, 'confidence': rf_conf},
        'voting_classifier':  {'disease': vc_pred, 'confidence': vc_conf},
        'final':              {'disease': final,   'confidence': final_conf},
        'warning':            warning,
        'disease_info':       info,
        'severity_color':     sev,
        'symptom_count':      len(selected),
    })

if __name__ == '__main__':
    app.run(debug=True)
