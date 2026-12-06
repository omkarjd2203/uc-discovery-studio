"""The shared six-question human and AI classification contract."""
SCHEMA_VERSION = "golden-6-v1"
UNKNOWN = "Unknown"
NONE = "None Explicitly Mentioned"
QUESTIONS = {
    "Q1":"Which service did the customer use?",
    "Q2":"What was the customer's primary need or expectation?",
    "Q3":"How was the customer's experience?",
    "Q4":"What influenced the customer's experience or repeat-booking decision?",
    "Q5":"What is the customer's repeat-booking behaviour?",
    "Q6":"What alternative did the customer use or consider?",
}
FIELD_NAMES = dict(zip(QUESTIONS,("service_category","customer_expectations","satisfaction","decision_drivers",
                                  "repeat_behaviour","alternative_providers")))
OPTIONS = {
    "Q1":("Cleaning","Beauty & Wellness","Appliance & AC Repair","Home Repair & Maintenance","Other",UNKNOWN),
    "Q2":("Quality & Reliability","Convenience & Availability","Affordable & Transparent Pricing",
          "Trust & Safety","Post-service Support",UNKNOWN),
    "Q3":("Satisfied","Dissatisfied","Mixed",UNKNOWN),
    "Q4":("Service Quality","Price","Availability & Scheduling","Trust & Professional Behaviour",
          "App & Service Discovery","Customer Support","No Further Need",UNKNOWN),
    "Q5":("Booked Again","Did Not Book Again","Willing to Return","Unwilling to Return",UNKNOWN),
    "Q6":("Local Vendor / Known Professional","Friends / Family / Community","Competitor","DIY",NONE),
}
SINGLE = {"Q1","Q3","Q5"}
ABSENCE = {UNKNOWN,NONE}

def empty_label(question):
    return NONE if question=="Q6" else UNKNOWN

def normalized_labels(question, labels):
    selection=set(labels) or {empty_label(question)}
    if selection.difference(OPTIONS[question]):
        raise ValueError(f"{question}: choose a value from the question's options")
    if len(selection)>1 and (question in SINGLE or selection&ABSENCE):
        raise ValueError(f"{question}: use a single answer, or remove the absence option")
    return [option for option in OPTIONS[question] if option in selection]

