"""Quote-level recognizers and taxonomy for the v2 research pipeline."""
import re

# Taxonomy order applies only to display. A record can support several tags.
FRICTION = {
    "Pricing": {
        "Price creep": r"price (?:kept increasing|went up)|(?:increased|raised) (?:the )?(?:price|quote) (?:later|after)|(?:charged|asked for|demanded) (?:me )?(?:extra|more money).{0,50}(?:after (?:booking|arrival)|on arrival|than (?:the )?(?:quote|app))",
        "Hidden add-ons": r"hidden (?:costs?|charges?|fees?)|(?:extra|additional) (?:charges?|fees?) (?:weren.t disclosed|not mentioned)|(?:extra|additional) (?:charges?|fees?) .{0,40}(?:after booking|not shown|without telling)|(?:charged|asked|demanded).{0,24}(?:extra|additional).{0,20}(?:without|unmentioned|not (?:listed|shown))",
        "Unexpected consumable charges": r"(?:extra|additional|charged).{0,28}(?:cloth|chemical|consumable|cleaning solution)",
        "Checkout price mismatch": r"price.{0,35}(?:different|differs).{0,75}(?:final pric|checkout)|(?:checkout|final price).{0,40}(?:higher|different|mismatch)",
        "Unexpected inspection fees": r"(?:unexpected|extra).{0,16}(?:inspection|visiting|diagnostic) fee|charged.{0,30}(?:just to inspect|without checking)",
        "High service charges": r"too expensive|overpriced|(?:charges?|prices?|fees?|rates?) (?:are |is |were |too |very )*(?:high|excessive)|high (?:labou?r |service |repair )?(?:charges?|prices?|fees?|rates?)|bahu[mt] (?:zyada|jyada) (?:charge|paise)|bahut (?:meh[ae]nga|mahanga)|मह[ँं]?गा|दाम बहुत ज्यादा",
        "Local pricing advantage": r"local (?:vendor|technician|plumber|shop|repair).{0,35}(?:cheaper|less expensive|half the price)",
        "Discount dependency": r"(?:only|won.t book|would book).{0,30}(?:with|if).{0,20}(?:discount|coupon)",
    },
    "Availability": {
        "Weekend slot scarcity": r"no (?:slots?|availability).{0,20}(?:weekend|saturday|sunday)|(?:weekend|saturday|sunday).{0,20}(?:fully booked|no slots)",
        "No immediate availability": r"(?:no|zero) (?:available )?(?:slots?|appointments?|availability)|slots? (?:are |were |is )?(?:not|un)available|slot nahi mil|स्लॉट नहीं मिल",
        "Slot visibility before payment": r"(?:slots?|availability).{0,35}(?:not visible|can.t see|unavailable).{0,45}(?:before|until).{0,25}(?:pay|fee)|(?:pay|fee).{0,35}before.{0,20}(?:seeing|checking) (?:slots?|availability)",
        "Professional unavailable": r"no (?:one|professional|technician|person) (?:was |is |were )?(?:available|ava\b)|couldn.t assign (?:a |any )?(?:professional|technician)|(?:technician|professional)s? (?:were |are |was |is )?(?:not|un)available",
        "Last-minute cancellation": r"(?:cancel\w*.{0,25}(?:last minute|last moment)|(?:last.minute|last.moment) cancel)",
    },
    "Reliability": {
        "Silent rescheduling": r"(?:reschedul\w*|chang\w+ the (?:slot|time)).{0,35}(?:without inform|without telling|without notice|no notification)",
        "Professional no-show": r"(?:didn.t|did not|never) (?:show up|turn up|arrive|come at all)|no.show|(?:nobody|no one) (?:came|turned up|showed up)|(?:professional|technician|beautician|plumber|guy|he|she) (?:didn.t|did not|never) come|technician nahi aaya|टेक्नीशियन नहीं आया",
        "Late arrival": r"(?:arrived|came|showed up|reached) .{0,24}\blate\b|(?:arrived|came) late|late arrival",
        "Repeated schedule changes": r"(?:keep|kept|constantly) (?:on )?(?:chang\w+|reschedul\w+).{0,25}(?:slot|time|appointment)?|reschedul\w+ (?:repeatedly|multiple times|again and again)",
        "Unstable professional allocation": r"no stable and regular service|(?:different|new) (?:professional|technician) every time|kept (?:changing|reassigning) (?:the )?(?:professional|technician)",
    },
    "Service quality": {
        "Incomplete work": r"(?:did not|didn.t|never) (?:complete|finish|fix|repair)|(?:incomplete|unfinished|half.done) (?:work|service|job)|(?:left|leaving) .{0,25}(?:job|work) (?:unfinished|incomplete)|still (?:has not|isn.t) (?:been )?(?:fixed|repaired)|kaam (?:pura|poora) nahi|काम पूरा नहीं",
        "Scope and delivery mismatch": r"(?:only|didn.t) clean.{0,25}(?:instead|included)|(?:included|promised).{0,45}(?:didn.t do|not done|skipped)",
        "Recurring problem after repair": r"(?:stopped working|broke down|same (?:issue|problem)).{0,20}(?:again|after)|(?:after (?:the )?repair|within .{1,20} days).{0,35}(?:stopped working|broke down)|(?:problem|issue|fault) (?:came back|returned|recurred)|(?:stopped working|broke down).{0,22}(?:within|in just) .{0,15}(?:days?|weeks?)",
        "Inconsistent quality": r"(?:inconsistent|hit or miss) (?:service|quality)|quality (?:varies|keeps changing)",
        "Property damage": r"(?:damaged|broke|scratched|ruined) (?:my|our|the) (?:floor|wall|sofa|appliance|furniture|machine|tiles?)",
        "Lack of professional expertise": r"(?:unskilled|untrained|inexperienced) (?:technician|professional|staff)|(?:technician|professional).{0,25}(?:didn.t know|no knowledge)",
    },
    "Trust": {
        "Unnecessary part replacement": r"(?:unnecessary|needless) (?:part |parts )?replacement|(?:part|component).{0,20}(?:didn.t|did not) need replac",
        "Diagnosis credibility": r"(?:wrong|incorrect|false) diagnosis|quoted for two parts.{0,80}one needed replacing",
        "Misleading service claims": r"(?:false|misleading) (?:claim|advertis|promise)|advertised.{0,40}(?:didn.t include|not provided)",
        "Lack of price transparency": r"transparent.{0,26}(?:price|pricing|bill)|(?:price|cost|charg\w*) (?:only )?(?:was |were )?(?:disclosed|shown|revealed) after|hidden (?:costs?|fees?|charges?)",
        "Safety concerns": r"(?:felt|feel) unsafe|safety concern|harass(?:ed|ment)|threaten(?:ed|ing)",
        "Unprofessional conduct": r"unprofessional (?:behavio[u]?r|staff|technician|conduct)|(?:rude|abusive) (?:staff|professional|technician)|(?:was|were) (?:very )?rude",
    },
    "Professional continuity": {
        "Same-professional rebooking": r"(?:rebook|book|request|choose).{0,18}(?:the )?same (?:professional|technician|person|beautician)|call (?:her|him) again",
        "Trust in individual professional": r"(?:only |really )?trust (?:her|him|my technician|that professional)",
        "Preference for familiar professional": r"(?:prefer|want|need) (?:the )?same (?:professional|technician|person|beautician)",
        "Direct professional contact": r"(?:called|contacted|paid|booked) (?:the |my )?(?:technician|professional) directly|off the app",
        "Professional inconsistency": r"(?:different|new) (?:professional|technician) every time",
    },
    "Post-service": {
        "Inaccessible human support": r"(?:can.t|cannot|couldn.t|unable to|difficult to|no way to) (?:reach|contact|talk to|call|connect to).{0,24}(?:support|customer care|human|anyone)|(?:unhelpful|only|again an) (?:AI )?(?:chat)?bot|no (?:human support|customer care number|number to call)|(?:customer care|support).{0,25}(?:doesn.t reply|unreachable|not reachable|no contact number|doesn.t pick up)|(?:customer care|support) se baat nahi",
        "Unresolved complaint": r"(?:complaint|ticket|issue).{0,32}(?:unresolved|not resolved|closed without)|(?:still |yet )?no (?:resolution|solution)",
        "Refund friction": r"refund.{0,35}(?:not (?:received|issued|given)|pending|denied|refused)|(?:no|never received|didn.t get|refus\w+ to give) (?:my |a |the )?refund",
        "Warranty friction": r"(?:issues?|problem|delay).{0,15}(?:with|claiming) warranty|warranty.{0,30}(?:not honored|denied|refused|expired|delay)|(?:claim|honou?r) warranty.{0,25}(?:took|takes) .{0,15}long",
        "Lack of follow-up": r"(?:no|never got|didn.t get) (?:any |a )?(?:follow.up|callback|call back)",
        "Lack of repair accountability": r"(?:refused|won.t|wouldn.t) (?:come back|take responsibility|fix it again)",
        "Service durability concerns": r"(?:worked|lasted) (?:only|for just) .{0,25}(?:days?|weeks?|hours?)|(?:broke|stopped working) (?:again )?(?:within|in just) .{0,20}(?:days?|weeks?|hours?)",
    },
    "Repeat convenience": {
        "Difficult repeat booking": r"(?:can.t|cannot|unable to|difficult to) (?:rebook|book again)",
        "Lack of maintenance reminders": r"(?:no|never got) (?:maintenance|service) reminders?",
        "Missed service recall": r"(?:forgot|missed) (?:my |the )?(?:next|annual|regular) service",
        "Lack of service history": r"(?:no|can.t find|missing) (?:my |the )?(?:service|booking) history",
        "Repeat service identification": r"(?:don.t know|can.t remember) which (?:service|package) (?:i|we) (?:booked|used)",
    },
    "Local competition": {
        "Established local vendor relationship": r"(?:my |our )?(?:regular|usual|longtime|trusted) local (?:vendor|technician|plumber|repairman)",
        "Faster local service": r"local (?:vendor|plumber|technician|service).{0,35}(?:faster|quicker|same day)",
        "Local pricing advantage": r"local (?:vendor|technician|plumber|shop|repair).{0,35}(?:cheaper|less expensive|half the price)",
        "Familiarity and personal trust": r"(?:trust|know) (?:my |our |the )?local (?:vendor|technician|plumber)",
        "Flexible scheduling": r"local (?:vendor|technician|plumber).{0,35}(?:flexible|whenever|any time)",
        "Local second opinion": r"second opinion.{0,65}local|local (?:vendor|technician|plumber).{0,65}second opinion",
    },
    "Awareness and discovery": {
        "Lack of category awareness": r"(?:didn.t know|wasn.t aware) (?:that )?(?:uc|urban company|you) (?:offer|provide|do)",
        "Service selection confusion": r"(?:confused|couldn.t decide|not sure) (?:about |of )?which (?:service|package|option)",
        "Difficulty identifying required service": r"(?:don.t know|couldn.t tell|not sure) (?:what|which) (?:repair|service) (?:i|we) need",
        "Inadequate service information": r"(?:unclear|no information|no details).{0,30}(?:what.s included|service scope|package)",
        "Cross-category discovery barriers": r"(?:couldn.t|can.t|unable to) find (?:other|related|additional) services",
    },
    "Other": {"Emerging evidence-supported friction": r"(?!)"},
}
POSITIVE = {
    "Professional expertise": r"(?:highly |very )?(?:skilled|well.trained|knowledgeable|expert) (?:(?:and|&) talented )?(?:technician|professional|staff)|(?:technician|professional) (?:was |is )?(?:very )?knowledgeable",
    "Polite professional behaviour": r"(?:polite|courteous|respectful|gentle) (?:staff|technician|professional|behaviou?r)|(?:was|were) (?:very |extremely )?(?:polite|courteous|respectful)",
    "Clean and hygienic execution": r"(?:left|kept) (?:it|everything|the place) (?:very )?(?:clean|spotless)|(?:clean and hygienic|hygienic service)",
    "Reliable service quality": r"(?:always|consistently) (?:good|great|excellent|reliable) (?:work|service|quality)",
    "Transparent pricing": r"(?:transparent|upfront|clear) pri(?:ce|cing)|no hidden (?:charges|fees|costs)",
    "Convenient booking": r"(?:easy|convenient|simple) to book|(?:easy|convenient|simple) booking",
    "Time saving": r"(?:saves?|saved) (?:me |us |a lot of )?time|time.saving",
    "Trusted brand": r"(?:trust|trusted) (?:the brand|urban company|uc\b)",
    "Safe in-home experience": r"felt (?:very )?safe|safe (?:and secure )?at home",
    "Affordable service": r"(?:reasonable|affordable|fair) (?:prices?|rates?|charges?|service)|value for money",
    "Effective issue resolution": r"(?:resolved|solved) (?:it|the issue|my complaint|the problem)",
    "Successful repair": r"fixed (?:my|the|our|it\b)|(?:working|works) (?:perfectly|like new)",
    "Same-professional trust": r"trust (?:her|him|my technician|that professional)",
    "Positive long-term experience": r"(?:always|for years).{0,24}(?:happy|satisfied|excellent)|(?:happy|satisfied).{0,24}for years",
    "Ease of repeat booking": r"(?:easy|simple) to (?:rebook|book again)",
}
SERVICE = {
    "AC & Appliance Repair": r"\b(?:ac service|ac servicing|ac repair|ac installation|ac gas|air.?condition(?:er|ing)|split ac|window ac|appliance repair|washing machine|geyser|fridge|refrigerator|microwave|dishwasher|chimney|water heater)\b|\b(?:my|our|the) ac\b|एसी",
    "Salon & Grooming": r"\b(?:sal+oon|salon|grooming|beautician|beauty service|facial|hair.?cut|waxing|pedicure|manicure|threading|bridal makeup|massage|spa)\b",
    "Home Cleaning": r"\b(?:(?:home|house|kitchen|floor|apartment|full home|deep) clean(?:ing|ed)|cleaning services?)\b",
    "Bathroom Cleaning": r"\b(?:bathroom|washroom|toilet) clean(?:ing|ed)?\b",
    "Sofa & Carpet Cleaning": r"\b(?:sofa|carpet|rug|upholstery|mattress) (?:clean(?:ing|ed)?|shampoo(?:ing)?)\b|\bclean(?:ing|ed)? (?:my |the )?(?:sofa|carpet|rug)\b",
    "Pest Control": r"\b(?:pest control|cockroach treatment|termite|bed.?bug|fumigation)\w*\b",
    "Plumbing": r"\b(?:plumb\w*|leak(?:ing|y) (?:tap|pipe)|blocked drain|tap installation)\b",
    "Electrical": r"\b(?:electrician|electrical (?:work|repair)|switchboard|ceiling fan|wiring repair)\b",
    "Carpentry": r"\b(?:carpent\w*|door latch|furniture assembly|cabinet repair)\b",
    "Painting": r"\b(?:wall paint(?:ing)?|painting (?:service|work)|repaint\w*|house painting|painter)\b",
    "Water Purifier Services": r"\b(?:water purifi\w*|aquaguard|ro (?:filter|service|repair|purifier)|water filter servic\w*)\b",
}
STAGES = ["Need identification", "Provider consideration", "Service discovery", "Service selection",
          "Price evaluation", "Slot selection", "Booking", "Service delivery", "Post-service",
          "Future service requirement", "Repeat booking"]
FRICTION_STAGE = dict(zip(FRICTION, ["Price evaluation", "Slot selection", "Booking", "Service delivery",
    "Service delivery", "Repeat booking", "Post-service", "Repeat booking", "Provider consideration",
    "Service discovery", "Service delivery"]))

def hits(pattern, text):
    return re.search(pattern, text, re.I)

def segments(text):
    return [s.strip() for s in re.split(r"(?<=[.!?।])\s+|[;\n]+", text) if s.strip()]

def positive_hits(pattern, text):
    return any(not hits(r"\b(?:not|never|hardly|no)\b.{0,19}$", text[max(0, m.start()-26):m.start()])
               for m in re.finditer(pattern, text, re.I))

