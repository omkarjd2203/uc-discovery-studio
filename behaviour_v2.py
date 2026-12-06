"""Conservative behavioural evidence recognizers independent of legacy rules."""
import re

from friction_v2 import hits

VALUES = {
    "actual_repeat_status": ["Reported repeat", "Explicit non-repeat"],
    "repeat_booking_outcome": ["Completed", "Booked", "Cancelled", "Refunded", "Redo or warranty"],
    "future_intention": ["Positive", "Negative", "Conditional"],
    "customer_relationship": ["First-time customer", "Repeat customer reported", "Long-term customer reported"],
    "provider_preference": ["Urban Company", "Local vendor", "Individual professional", "Competitor", "No preference"],
    "actual_repeat_time_window": ["Days 1-30", "Days 31-60", "Days 61-90", "Beyond 90 days"],
}
RECOVERY = r"\b(?:warranty|redo|rework|revisit|free revisit|under guarantee|वारंटी)\b"
UC = r"(?:urban company|urbanclap|\buc\b|this (?:app|service)|your service|their (?:regular )?service)"
LOCAL = r"\blocal (?:vendor|technician|repairman|plumber|electrician|shop|service|professional)s?\b"
COMPETITOR = r"\b(?:nobroker|housejoy|yes madam|competitor)\b"
LOCAL_ACTUAL = r"(?:called|hired|used|went with|booked|got it done by|contacted|using) (?:a |an |the |my |our )?" + LOCAL
BOOK = r"(?:book(?:ing)?|us(?:e|ing)|hir(?:e|ing)|call(?:ing)?|com(?:e|ing) back|return(?:ing)?|order(?:ing)?)"
AGAIN = r"\b(?:again|next time|another (?:service|booking)|in future)\b"
FUTURE = r"\b(?:will|would|going to|plan to|intend to|definitely)\b"
NEG = r"\b(?:not|never|no longer|don.t|won.t|wouldn.t|didn.t|haven.t|hasn.t|can.t|cannot)\b"
CONDITIONAL = r"\b(?:if|unless|provided that|only when|might|may|would consider|wish|whether|hoping)\b"
PAST_REPEAT = (
    r"\b(?:i|we) (?:have |had )?(?:booked|used|hired|ordered|availed|took) .{0,75}(?:\bagain\b|\btwice\b|\bmultiple times\b)"
    r"|\b(?:i|we) (?:have )?had (?:multiple|several|two|three|many) (?:services|bookings|appointments)\b"
    r"|\b(?:i|we) (?:have |had |then )?(?:rebooked|booked again|made another booking)\b|^booked again\b"
    r"|\b(?:i|we) (?:have )?used to book regularly\b|\b(?:i|we) (?:have |had )?(?:used|been using).{0,45}\bregularly\b"
    r"|\b(?:second|third|fourth) (?:booking|appointment|service) (?:was |got )?(?:completed|finished|cancelled|refunded)\b"
    r"|(?:maine|humne) .{0,35}(?:dobara|phir se) .{0,20}(?:book kiya|service li)"
    r"|मैंने.{0,30}(?:फिर से|दोबारा).{0,20}(?:बुक किया|सेवा ली)"
)
LONG = (
    r"(?:\b(?:i|we) (?:have |had )?(?:used|been using)|\b(?:regular|loyal|long.time) customer|\bcustomer (?:here )?since|\byrs? using their regular service)"
    r".{0,50}(?:\bfor (?:\w+ )?(?:years?|yrs?)\b|\bsince (?:20\d\d|last year)|\byrs? using their regular service|since\b)"
    r"|(?:\d+|two|three|many|several) (?:years?|yrs?) using their regular service"
)

def behaviour(text, source="", summary=False):
    """Return explicit claims for a coherent statement. Summary facts stay attributed."""
    text = text.replace("’", "'").replace("‘", "'")
    found = {}
    def add(field, value):
        found.setdefault(field, set()).add(value)

    recovery = hits(RECOVERY, text)
    hypothetical = hits(CONDITIONAL, text)
    external = hits(LOCAL_ACTUAL + "|" + COMPETITOR, text) and not hits(UC, text)
    explicit_no = hits(r"\b(?:i|we) (?:never|did not|didn.t|have not|haven.t) (?:book(?:ed)?|us(?:e|ed)|return(?:ed)?) (?:.{0,25} )?again\b", text)
    long_term = hits(LONG, text)
    if hits(r"\b(?:my|our|i.m a|i am a|was my) first.time (?:customer|book\w*|us\w*|service)|\b(?:using|booking on) .{0,30} for the first time", text):
        add("customer_relationship", "First-time customer")
    if recovery:
        if hits(r"(?:booked|scheduled|came|visited|used|claimed|claiming)", text) and not hypothetical:
            add("repeat_booking_outcome", "Redo or warranty")
            if hits(r"\brefund(?:ed| was issued)\b", text):
                add("repeat_booking_outcome", "Refunded")
    elif not (summary or external or hypothetical):
        if explicit_no:
            add("actual_repeat_status", "Explicit non-repeat")
        elif not hits(NEG, text) and (hits(PAST_REPEAT, text) or long_term):
            add("actual_repeat_status", "Reported repeat")
            add("customer_relationship", "Long-term customer reported" if long_term else "Repeat customer reported")
            if hits(r"(?:second|third|fourth|repeat) .{0,12}(?:booking|service).{0,22}(?:completed|finished)|(?:booked|used) .{0,35}again.{0,25}(?:was completed|was finished)", text):
                add("repeat_booking_outcome", "Completed")
            elif hits(r"\brefund(?:ed| was issued)\b", text):
                add("repeat_booking_outcome", "Refunded")
            elif hits(r"\bcancell?ed\b", text):
                add("repeat_booking_outcome", "Cancelled")
            elif hits(r"\b(?:booked|rebooked)\b", text):
                add("repeat_booking_outcome", "Booked")
            elapsed = hits(r"\b(\d{1,4})\s*(days?|weeks?)\s+(?:after|since) (?:my |our |the )?(?:first|initial|prior|previous) (?:completed (?:booking|service)|(?:booking|service) (?:was )?completed)", text)
            if elapsed and "Completed" in found.get("repeat_booking_outcome", ()):
                days = int(elapsed[1]) * (7 if elapsed[2].lower().startswith("week") else 1)
                if days:
                    add("actual_repeat_time_window", "Days 1-30" if days <= 30 else
                        "Days 31-60" if days <= 60 else "Days 61-90" if days <= 90 else "Beyond 90 days")

    if hits(r"\b(?:prefer|rather|would choose|would go with|will use)\b.{0,40}" + LOCAL, text):
        add("provider_preference", "Local vendor")
    elif hits(r"\b(?:prefer|rather|would choose|would go with)\b.{0,40}" + COMPETITOR, text):
        add("provider_preference", "Competitor")
    elif hits(r"\b(?:prefer|rather|would choose|would go with)\b.{0,35}" + UC, text):
        add("provider_preference", "Urban Company")
    elif hits(r"\b(?:no preference|either provider is fine)\b", text):
        add("provider_preference", "No preference")
    if hits(r"(?:call|book|request|prefer|rebook).{0,22}(?:her again|him again|same (?:professional|technician|beautician|person))", text):
        if not hits(r"(?:cannot|can.t|don.t want to|will not|won.t).{0,18}(?:call|book|request|rebook)", text):
            add("provider_preference", "Individual professional")
    if hits(LOCAL_ACTUAL, text) and not hypothetical and not hits(r"(?:never|didn.t|did not|haven.t|would|will|considering) .{0,20}(?:called|hired|used|went|booked|contacted|using)", text):
        add("actual_next_provider", "Local vendor")
        add("off_app_behaviour", "Existing local vendor" if hits(r"regular|usual|trusted", text) else "Local technician")
    if not summary and not recovery:
        negative = hits(r"(?:\bnever|\bwon.t|\bwill not|\bnot going to) .{0,12}" + BOOK + r"\b.{0,36}" + AGAIN
                        + r"|(?:dobara|phir se).{0,24}(?:nahi karunga|nahi karungi|nahi book kar)|(?:फिर से|दोबारा).{0,30}(?:नहीं करूँगा|नहीं करूंगा|नहीं करूंगी|नहीं करूँगी)", text)
        positive = hits(FUTURE + r".{0,38}" + BOOK + r"\b.{0,30}" + AGAIN
                        + r"|\b(?:dobara|phir se).{0,20}(?:book karunga|book karungi|service lunga)"
                        + r"|(?:फिर से|दोबारा).{0,20}(?:बुक करूँगा|बुक करूंगा|बुक करूँगी|बुक करूंगी)", text)
        tentative = hits(r"\b(?:might|may|would consider)\b.{0,22}" + BOOK + r"\b.{0,32}" + AGAIN, text)
        if negative:
            add("future_intention", "Conditional" if hypothetical else "Negative")
        elif tentative and not hits(NEG, text):
            add("future_intention", "Conditional")
        elif positive and not hits(NEG, text):
            add("future_intention", "Conditional" if hypothetical else "Positive")
    return found

