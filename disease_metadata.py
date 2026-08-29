"""
Disease Knowledge Base & Metadata Definitions
Provides medical context, descriptions, precautions, specialist recommendations,
and risk severity levels for disease prediction mapping.
"""

DISEASE_KNOWLEDGE_BASE = {
    "AIDS": {
        "description": "Acquired Immunodeficiency Syndrome (AIDS) is a chronic, potentially life-threatening condition caused by the Human Immunodeficiency Virus (HIV) which damages the immune system.",
        "precautions": [
            "Consult an infectious disease specialist immediately",
            "Follow prescribed Antiretroviral Therapy (ART) strictly",
            "Maintain strict personal hygiene and practice safe sex",
            "Avoid sharing needles or personal care items"
        ],
        "specialist": "Infectious Disease Specialist / Immunologist",
        "severity": "Critical"
    },
    "Acne": {
        "description": "A common skin condition occurring when hair follicles become plugged with oil and dead skin cells, causing pimples, blackheads, or whiteheads.",
        "precautions": [
            "Wash face twice daily with a mild cleanser",
            "Avoid touching or squeezing pimples",
            "Use non-comedogenic skin products and sunscreen",
            "Maintain a balanced diet low in refined sugars"
        ],
        "specialist": "Dermatologist",
        "severity": "Low"
    },
    "Alcoholic hepatitis": {
        "description": "Inflammation of the liver caused by heavy alcohol consumption, leading to liver damage, jaundice, and abdominal swelling.",
        "precautions": [
            "Stop alcohol consumption immediately and permanently",
            "Follow a high-calorie, nutrient-rich diet",
            "Consult a hepatologist for liver function management",
            "Undergo periodic liver function tests and ultrasound"
        ],
        "specialist": "Hepatologist / Gastroenterologist",
        "severity": "High"
    },
    "Allergy": {
        "description": "A condition in which the immune system reacts abnormally to a foreign substance such as pollen, pet dander, or specific foods.",
        "precautions": [
            "Identify and avoid known allergen triggers",
            "Keep antihistamines or prescribed meds available",
            "Maintain clean indoors with air purifiers/filters",
            "Consult an allergist for allergy testing"
        ],
        "specialist": "Allergist / Clinical Immunologist",
        "severity": "Low"
    },
    "Arthritis": {
        "description": "Inflammation of one or more joints, causing pain, stiffness, and reduced range of motion, which may worsen with age.",
        "precautions": [
            "Engage in low-impact joint exercises (swimming, walking)",
            "Apply hot/cold compresses to affected joints",
            "Maintain a healthy weight to reduce joint strain",
            "Consult a rheumatologist for anti-inflammatory therapy"
        ],
        "specialist": "Rheumatologist",
        "severity": "Moderate"
    },
    "Bronchial Asthma": {
        "description": "A chronic inflammatory airway disease characterized by episodic wheezing, shortness of breath, tightness in the chest, and coughing.",
        "precautions": [
            "Keep prescribed rescue inhaler accessible at all times",
            "Avoid cold air, dust, smoke, and pollution triggers",
            "Practice breathing exercises and peak-flow tracking",
            "Seek emergency care if severe shortness of breath occurs"
        ],
        "specialist": "Pulmonologist",
        "severity": "High"
    },
    "Cervical spondylosis": {
        "description": "Age-related wear and tear affecting the spinal disks in the neck, leading to pain, stiffness, and nerve compression.",
        "precautions": [
            "Maintain ergonomic posture while working and sleeping",
            "Perform neck strengthening and stretching exercises",
            "Use a cervical collar or supportive neck pillow",
            "Avoid heavy lifting and sudden neck movements"
        ],
        "specialist": "Orthopedic Specialist / Neurologist",
        "severity": "Moderate"
    },
    "Chicken pox": {
        "description": "A highly contagious viral infection caused by the Varicella-zoster virus, causing an itchy rash with red spots and fluid-filled blisters.",
        "precautions": [
            "Isolate until all blisters have crusted over",
            "Apply calamine lotion to relieve itching; do not scratch",
            "Take warm baths with baking soda or oatmeal",
            "Consult a physician for antiviral meds if high risk"
        ],
        "specialist": "General Physician / Dermatologist",
        "severity": "Moderate"
    },
    "Chronic cholestasis": {
        "description": "A condition where bile flow from the liver is reduced or blocked over a long period, causing severe itching, jaundice, and fat-soluble vitamin deficiency.",
        "precautions": [
            "Consult a gastroenterologist/hepatologist for diagnostic evaluation",
            "Take prescribed bile acid therapy and vitamin supplements",
            "Avoid alcohol and hepatotoxic medications",
            "Maintain low-fat nutritional intake"
        ],
        "specialist": "Hepatologist / Gastroenterologist",
        "severity": "High"
    },
    "Common Cold": {
        "description": "A viral infection of the upper respiratory tract primarily affecting the nose and throat, causing sneezing, congestion, and mild cough.",
        "precautions": [
            "Get adequate rest and stay well hydrated with warm fluids",
            "Use saline nasal sprays or steam inhalation",
            "Wash hands frequently to prevent spread",
            "Take over-the-counter pain relievers/decongestants as needed"
        ],
        "specialist": "General Physician",
        "severity": "Low"
    },
    "Covid": {
        "description": "An infectious respiratory disease caused by the SARS-CoV-2 virus, ranging from mild respiratory illness to severe pneumonia.",
        "precautions": [
            "Isolate to prevent transmission and wear a high-filtration mask",
            "Monitor blood oxygen saturation (SpO2) regularly",
            "Stay hydrated and rest adequately",
            "Seek immediate medical attention if SpO2 drops below 94% or breathing becomes difficult"
        ],
        "specialist": "Pulmonologist / Infectious Disease Specialist",
        "severity": "High"
    },
    "Dengue": {
        "description": "A mosquito-borne viral infection causing severe flu-like illness, high fever, severe headache, joint pain, and potential hemorrhagic complications.",
        "precautions": [
            "Monitor blood platelet count closely with regular blood tests",
            "Stay strictly hydrated with oral rehydration salts (ORS) and fluids",
            "Avoid non-steroidal anti-inflammatory drugs like ibuprofen (use paracetamol only)",
            "Prevent mosquito bites using repellents and nets"
        ],
        "specialist": "Infectious Disease Specialist / General Physician",
        "severity": "High"
    },
    "Diabetes": {
        "description": "A chronic metabolic disease characterized by elevated levels of blood glucose, leading over time to serious damage to the heart, blood vessels, eyes, kidneys, and nerves.",
        "precautions": [
            "Monitor blood glucose levels regularly",
            "Follow a balanced, low-glycemic dietary plan",
            "Engage in regular physical activity",
            "Take prescribed insulin or oral antidiabetic medications consistently"
        ],
        "specialist": "Endocrinologist",
        "severity": "High"
    },
    "Dimorphic hemorrhoids(piles)": {
        "description": "Swollen veins in the lower rectum and anus that cause discomfort, bleeding during bowel movements, and localized irritation.",
        "precautions": [
            "Eat high-fiber foods (fruits, vegetables, whole grains)",
            "Drink plenty of water to prevent constipation",
            "Avoid straining during bowel movements",
            "Take warm sitz baths for relief"
        ],
        "specialist": "Colorectal Surgeon / Gastroenterologist",
        "severity": "Moderate"
    },
    "Drug Reaction": {
        "description": "An adverse secondary reaction or allergic response caused by a drug or medication, manifesting as skin rash, fever, or swelling.",
        "precautions": [
            "Discontinue the suspected medication under physician guidance",
            "Seek immediate emergency evaluation if breathing difficulty or lip/throat swelling occurs",
            "Inform healthcare providers of all known drug allergies",
            "Use topical creams or antihistamines for symptom relief"
        ],
        "specialist": "Allergist / General Physician",
        "severity": "High"
    },
    "Fungal infection": {
        "description": "A superficial or systemic infection caused by fungi, affecting skin, nails, or mucous membranes with itching, redness, and scaling.",
        "precautions": [
            "Keep skin clean, dry, and cool",
            "Apply antifungal creams or powders as directed",
            "Avoid sharing towels, clothes, or personal items",
            "Wear loose-fitting, breathable cotton clothing"
        ],
        "specialist": "Dermatologist",
        "severity": "Low"
    },
    "GERD": {
        "description": "Gastroesophageal Reflux Disease occurs when stomach acid frequently flows back into the tube connecting your mouth and stomach, irritating the esophageal lining.",
        "precautions": [
            "Avoid spicy, fatty, acidic foods and caffeine",
            "Eat smaller, more frequent meals; do not lie down after eating",
            "Elevate the head of your bed while sleeping",
            "Consult a gastroenterologist for antacid/PPI therapy"
        ],
        "specialist": "Gastroenterologist",
        "severity": "Moderate"
    },
    "Gastroenteritis": {
        "description": "An intestinal infection marked by watery diarrhea, abdominal cramps, nausea or vomiting, and sometimes fever (stomach flu).",
        "precautions": [
            "Rehydrate vigorously using Oral Rehydration Solution (ORS)",
            "Eat bland, easy-to-digest foods (BRAT diet: Banana, Rice, Applesauce, Toast)",
            "Avoid dairy, caffeine, and alcohol until fully recovered",
            "Maintain strict hand sanitization"
        ],
        "specialist": "Gastroenterologist / General Physician",
        "severity": "Moderate"
    },
    "Heart attack": {
        "description": "A medical emergency occurring when blood flow to a part of the heart muscle is severely blocked, typically by a blood clot.",
        "precautions": [
            "CALL EMERGENCY SERVICES (911/112) IMMEDIATELY",
            "Chew an aspirin if recommended by emergency responders",
            "Keep the patient calm, seated, and comfortable",
            "Be prepared for CPR if trained and necessary"
        ],
        "specialist": "Cardiologist / Emergency Physician",
        "severity": "Critical"
    },
    "Hepatitis A": {
        "description": "A highly contagious liver infection caused by the Hepatitis A virus, transmitted through contaminated food or water.",
        "precautions": [
            "Get adequate rest and avoid alcohol completely",
            "Drink clean, boiled or bottled water and eat cooked meals",
            "Practice rigorous handwashing after using the restroom",
            "Undergo vaccination for long-term protection"
        ],
        "specialist": "Hepatologist / Gastroenterologist",
        "severity": "Moderate"
    },
    "Hepatitis B": {
        "description": "A serious liver infection caused by the Hepatitis B virus, transmitted through blood, semen, or other body fluids, potentially leading to chronic illness.",
        "precautions": [
            "Consult a hepatologist for antiviral management",
            "Avoid alcohol and hepatotoxic drugs completely",
            "Ensure close contacts are vaccinated against Hepatitis B",
            "Do not share razors, needles, or personal hygiene products"
        ],
        "specialist": "Hepatologist / Gastroenterologist",
        "severity": "High"
    },
    "Hepatitis C": {
        "description": "A viral infection caused by HCV that attacks the liver, leading to inflammation and scarring, transmitted primarily via infected blood.",
        "precautions": [
            "Consult a specialist for Direct-Acting Antiviral (DAA) treatment",
            "Abstain strictly from alcohol consumption",
            "Monitor liver enzymes and fibrosis stage",
            "Prevent blood exposure to family members"
        ],
        "specialist": "Hepatologist / Infectious Disease Specialist",
        "severity": "High"
    },
    "Hepatitis D": {
        "description": "A serious liver disease caused by the Hepatitis D virus, occurring only in individuals already infected with Hepatitis B.",
        "precautions": [
            "Seek specialized hepatology care immediately",
            "Adhere to antiviral and interferon therapeutic regimens",
            "Avoid alcohol and all liver stressors",
            "Undergo frequent monitoring of liver enzymes"
        ],
        "specialist": "Hepatologist",
        "severity": "Critical"
    },
    "Hepatitis E": {
        "description": "A liver disease caused by HEV, typically transmitted via fecal contamination of drinking water, particularly hazardous during pregnancy.",
        "precautions": [
            "Ensure access to clean, safe drinking water",
            "Maintain thorough food hygiene and sanitation",
            "Get plenty of bed rest and maintain hydration",
            "Pregnant women must seek immediate medical supervision"
        ],
        "specialist": "Hepatologist / Obstetrician (if pregnant)",
        "severity": "High"
    },
    "Hypertension": {
        "description": "A common condition in which the long-term force of the blood against artery walls is high enough to eventually cause health problems like heart disease.",
        "precautions": [
            "Reduce dietary sodium (salt) intake",
            "Exercise regularly for at least 30 minutes daily",
            "Monitor blood pressure levels consistently",
            "Take prescribed antihypertensive medications without skipping"
        ],
        "specialist": "Cardiologist / General Physician",
        "severity": "Moderate"
    },
    "Hyperthyroidism": {
        "description": "An overactive thyroid gland producing excess thyroid hormone, accelerating the body's metabolism and causing weight loss, rapid heartbeat, and anxiety.",
        "precautions": [
            "Consult an endocrinologist for antithyroid medications or beta-blockers",
            "Limit high-iodine foods (seaweed, iodized salt excessive use)",
            "Manage stress and practice relaxation techniques",
            "Monitor thyroid hormone levels (TSH, T3, T4)"
        ],
        "specialist": "Endocrinologist",
        "severity": "Moderate"
    },
    "Hypoglycemia": {
        "description": "An abnormally low level of blood sugar (glucose), often associated with diabetes treatment, causing shakiness, sweating, confusion, and dizziness.",
        "precautions": [
            "Consume 15-20 grams of fast-acting carbohydrates immediately (fruit juice, candy, glucose tabs)",
            "Re-check blood glucose after 15 minutes",
            "Carry fast-acting glucose sources at all times",
            "Consult your endocrinologist to adjust diabetes medications"
        ],
        "specialist": "Endocrinologist / General Physician",
        "severity": "High"
    },
    "Hypothyroidism": {
        "description": "An underactive thyroid gland unable to produce enough thyroid hormone, causing fatigue, weight gain, cold intolerance, and depression.",
        "precautions": [
            "Take daily thyroid hormone replacement (levothyroxine) as prescribed",
            "Take medication on an empty stomach in the morning",
            "Have routine TSH blood tests to monitor levels",
            "Maintain a fiber-rich, balanced diet"
        ],
        "specialist": "Endocrinologist",
        "severity": "Moderate"
    },
    "Impetigo": {
        "description": "A contagious bacterial skin infection common in young children, forming red sores that pop and develop honey-colored crusts.",
        "precautions": [
            "Apply topical antibiotic ointment or take oral antibiotics as prescribed",
            "Gently wash sores with warm water and soap",
            "Keep infected areas covered with loose gauze",
            "Wash linens and clothes daily in hot water"
        ],
        "specialist": "Dermatologist / Pediatrician",
        "severity": "Low"
    },
    "Jaundice": {
        "description": "A yellowish pigmentation of the skin, eyes, and mucous membranes caused by high bilirubin levels in the blood, indicating underlying liver or gallbladder dysfunction.",
        "precautions": [
            "Consult a gastroenterologist/hepatologist to identify the underlying cause",
            "Avoid alcohol, fried, and heavy foods completely",
            "Maintain adequate hydration and bed rest",
            "Undergo liver ultrasound and blood panel tests"
        ],
        "specialist": "Hepatologist / Gastroenterologist",
        "severity": "High"
    },
    "Malaria": {
        "description": "A mosquito-borne infectious disease caused by Plasmodium parasites, characterized by high fever, severe chills, sweating, and headache.",
        "precautions": [
            "Seek immediate medical diagnosis via blood smear / RDT",
            "Complete full course of prescribed antimalarial medications",
            "Use insect repellent, bed nets, and wear long sleeves",
            "Stay well hydrated and manage fever with paracetamol"
        ],
        "specialist": "Infectious Disease Specialist",
        "severity": "High"
    },
    "Migraine": {
        "description": "A neurological condition causing intense, throbbing headaches, often accompanied by nausea, vomiting, and extreme sensitivity to light and sound.",
        "precautions": [
            "Rest in a quiet, dark room during an attack",
            "Identify and avoid headache triggers (stress, specific foods, bright light)",
            "Apply cold compresses to forehead or temples",
            "Consult a neurologist for preventative and acute therapy"
        ],
        "specialist": "Neurologist",
        "severity": "Moderate"
    },
    "Osteoarthritis": {
        "description": "The most common form of arthritis, occurring when the protective cartilage that cushions the ends of bones wears down over time.",
        "precautions": [
            "Perform joint-friendly exercises like swimming or cycling",
            "Maintain healthy weight to relieve pressure on knees and hips",
            "Use physical therapy and supportive footwear",
            "Take joint supplements or pain relief under medical advice"
        ],
        "specialist": "Orthopedic Surgeon / Rheumatologist",
        "severity": "Moderate"
    },
    "Paralysis (brain hemorrhage)": {
        "description": "Loss of muscle function in parts of the body resulting from a hemorrhagic stroke (bleeding in the brain), constituting a critical medical emergency.",
        "precautions": [
            "SEEK IMMEDIATE EMERGENCY MEDICAL CARE (STROKE PROTOCOL)",
            "Do not give any food or liquid by mouth",
            "Keep the patient calm and lying flat with head slightly elevated",
            "Initiate neuro-rehabilitation and physical therapy as early as possible after stabilization"
        ],
        "specialist": "Neurologist / Neurosurgeon / Emergency Physician",
        "severity": "Critical"
    },
    "Paroxysmal Positional Vertigo": {
        "description": "A disorder arising in the inner ear causing recurring episodes of spinning sensation (vertigo) triggered by specific changes in head position.",
        "precautions": [
            "Perform canalith repositioning maneuvers (such as Epley maneuver) under guidance",
            "Avoid sudden head movements or lying flat abruptly",
            "Sit down immediately when feeling dizzy to prevent falls",
            "Consult an ENT specialist for vestibular rehabilitation"
        ],
        "specialist": "ENT Specialist / Neurologist",
        "severity": "Moderate"
    },
    "Peptic ulcer disease": {
        "description": "Sores that develop on the inside lining of the stomach and upper portion of the small intestine, causing burning stomach pain.",
        "precautions": [
            "Avoid NSAIDs (like aspirin, ibuprofen) which worsen stomach lining damage",
            "Limit alcohol, caffeine, and spicy foods",
            "Take prescribed PPIs or H2 blockers to reduce stomach acid",
            "Test for H. pylori bacterial infection"
        ],
        "specialist": "Gastroenterologist",
        "severity": "Moderate"
    },
    "Pneumonia": {
        "description": "An infection that inflames air sacs in one or both lungs, which may fill with fluid or pus, causing cough, fever, chills, and difficulty breathing.",
        "precautions": [
            "Consult a physician immediately for antibiotic/antiviral treatment",
            "Get plenty of rest and drink liquids to thin mucus",
            "Use a humidifier or steam inhalation",
            "Seek emergency care if severe shortness of breath or blue lips develop"
        ],
        "specialist": "Pulmonologist / General Physician",
        "severity": "High"
    },
    "Psoriasis": {
        "description": "An autoimmune skin disease that causes skin cells to multiply up to 10 times faster than normal, building up into bumpy red patches covered with white scales.",
        "precautions": [
            "Keep skin moist with thick emollients and ointments",
            "Avoid skin injury, stress, and smoking which trigger flare-ups",
            "Expose skin to small, controlled amounts of sunlight",
            "Consult a dermatologist for topical, phototherapy, or biologic treatments"
        ],
        "specialist": "Dermatologist",
        "severity": "Moderate"
    },
    "Tuberculosis": {
        "description": "A potentially serious infectious bacterial disease caused by Mycobacterium tuberculosis that mainly affects the lungs.",
        "precautions": [
            "Complete the full 6-9 month Directly Observed Treatment Short-course (DOTS)",
            "Cover mouth when coughing and wear a mask",
            "Ensure well-ventilated living space",
            "Undergo regular sputum tests and chest X-rays"
        ],
        "specialist": "Pulmonologist / Infectious Disease Specialist",
        "severity": "High"
    },
    "Typhoid": {
        "description": "A bacterial infection caused by Salmonella typhi, spreading through contaminated food and water, causing high sustained fever, weakness, and abdominal pain.",
        "precautions": [
            "Complete full course of prescribed antibiotics",
            "Drink only safe, boiled or purified water",
            "Eat freshly cooked, soft foods; avoid street food",
            "Wash hands thoroughly before handling food"
        ],
        "specialist": "Infectious Disease Specialist / General Physician",
        "severity": "High"
    },
    "Urinary tract infection": {
        "description": "An infection in any part of the urinary system (kidneys, bladder, or urethra), causing burning sensation during urination and frequent urge to urinate.",
        "precautions": [
            "Drink plenty of water to help flush out bacteria",
            "Complete prescribed course of antibiotics fully",
            "Wipe from front to back to prevent bacterial spread",
            "Avoid irritating fluids like caffeine and alcohol"
        ],
        "specialist": "Urologist / General Physician",
        "severity": "Moderate"
    },
    "Varicose veins": {
        "description": "Gnarled, enlarged veins, most commonly appearing in the legs and feet, caused by weak or damaged vein valves.",
        "precautions": [
            "Elevate legs above heart level when resting",
            "Wear compression stockings as recommended",
            "Avoid standing or sitting for long periods without moving",
            "Exercise regularly to improve leg circulation"
        ],
        "specialist": "Vascular Surgeon / Phlebologist",
        "severity": "Low"
    }
}

# Fallback for unknown or unlisted diseases
DEFAULT_DISEASE_INFO = {
    "description": "A medical condition characterized by the reported symptom constellation. Clinical evaluation recommended.",
    "precautions": [
        "Consult a qualified healthcare professional for formal diagnosis",
        "Monitor symptoms and record any changes or severity",
        "Maintain adequate hydration and rest",
        "Seek emergency medical attention if severe symptoms develop"
    ],
    "specialist": "General Physician",
    "severity": "Moderate"
}

def get_disease_info(disease_name: str) -> dict:
    """Retrieve metadata dictionary for a given disease name with fallback."""
    # Normalize disease name string
    cleaned_name = disease_name.strip()
    if cleaned_name in DISEASE_KNOWLEDGE_BASE:
        return DISEASE_KNOWLEDGE_BASE[cleaned_name]
    
    # Try fuzzy match / alternate key lookups
    for key, info in DISEASE_KNOWLEDGE_BASE.items():
        if key.lower() == cleaned_name.lower():
            return info
            
    return DEFAULT_DISEASE_INFO
