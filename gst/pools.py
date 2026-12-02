"""Entity pools (company names, people, places, brands), split into disjoint train and test pools.

Every name, brand, city, street and area used for test invoices is absent from training (plan section 5),
so a high test score cannot come from memorised names.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .states import PIN_PREFIXES

_POOLS: dict[str, dict] = {
    "train": {
        "first_names": [
            "Rahul", "Amit", "Priya", "Sunita", "Rajesh", "Neha", "Vikram", "Anjali", "Suresh", "Kavita",
            "Arjun", "Pooja", "Manoj", "Deepa", "Sanjay", "Meena", "Karan", "Ritu", "Ashok", "Swati",
            "Nitin", "Rekha", "Harish", "Divya", "Gopal", "Lata", "Ravi", "Shweta", "Mahesh", "Asha",
            "Prakash", "Geeta", "Dinesh", "Usha", "Anil", "Seema",
        ],
        "surnames": [
            "Sharma", "Patel", "Reddy", "Iyer", "Nair", "Gupta", "Agarwal", "Joshi", "Kulkarni", "Deshpande",
            "Mehta", "Shah", "Singh", "Verma", "Rao", "Pillai", "Banerjee", "Chatterjee", "Das", "Khan",
            "Sheikh", "Fernandes", "Menon", "Bhat", "Jain", "Chauhan", "Yadav", "Mishra", "Pandey", "Saxena",
        ],
        "cores": [
            "Balaji", "Krishna", "Laxmi", "Ganesh", "Sai", "Om Sai", "Durga", "Mahalaxmi", "Shiv Shakti",
            "Ambika", "Jai Bharat", "Kaveri", "Sahyadri", "Vindhya", "Gayatri", "Annapurna", "Hanuman",
            "Jagdamba", "Kailash", "Mangalam", "Navrang", "Pragati", "Samarth", "Shree Ram", "Siddhi",
            "Triveni", "Umiya", "Vishwakarma", "Yamuna", "Zenith", "Apex", "Bharat", "Galaxy", "Global",
            "National", "Metro", "Prime", "Pioneer", "Royal", "Star", "Sunrise", "Classic", "Venus",
        ],
        "brands": [
            "Suryodaya", "Navkiran", "Akshaydeep", "Trinetra", "Vasundhara", "Mayur", "Shubham", "Swastik",
            "Nilgiri", "Kirti", "Arihant", "Parth", "Ruchi", "Saral", "Tejas", "Ujwal", "Vikas", "Amber",
            "Bluebird", "Coral", "Delta", "Everest", "Falcon", "Indus",
        ],
        "areas": [
            "MG Road", "Station Road", "Gandhi Nagar", "Nehru Place", "Industrial Area Phase 1", "MIDC",
            "Ring Road", "Market Yard", "Civil Lines", "Sector 18", "Laxmi Road", "Shivaji Nagar",
            "Ashok Nagar", "Model Town", "Rajaji Nagar", "Anna Salai", "Park Street", "Bank Road",
            "Transport Nagar", "Sadar Bazar", "Mall Road", "Lal Bagh", "Camp Area", "Kothrud",
        ],
        "buildings": [
            "Shree Complex", "Sai Plaza", "Ganga Towers", "Om Arcade", "Sunshine Chambers", "Gold Coin House",
            "Trade Centre", "Laxmi Bhavan", "Krishna Estate", "City Mall",
        ],
        "cities": {
            "Maharashtra": ["Mumbai", "Pune", "Nagpur", "Thane"],
            "Karnataka": ["Bengaluru", "Mysuru"],
            "Tamil Nadu": ["Chennai", "Coimbatore"],
            "Delhi": ["New Delhi"],
            "Gujarat": ["Ahmedabad", "Surat"],
            "Uttar Pradesh": ["Lucknow", "Kanpur", "Noida"],
            "West Bengal": ["Kolkata", "Howrah"],
            "Telangana": ["Hyderabad", "Karimnagar"],
            "Rajasthan": ["Jaipur", "Jodhpur"],
            "Madhya Pradesh": ["Indore", "Bhopal"],
            "Kerala": ["Kochi", "Thiruvananthapuram"],
            "Punjab": ["Ludhiana", "Amritsar"],
            "Haryana": ["Gurugram", "Faridabad"],
            "Bihar": ["Patna", "Muzaffarpur"],
            "Odisha": ["Bhubaneswar", "Cuttack"],
            "Andhra Pradesh": ["Visakhapatnam", "Vijayawada"],
            "Assam": ["Guwahati", "Silchar"],
            "Jharkhand": ["Ranchi", "Jamshedpur"],
            "Chhattisgarh": ["Raipur", "Bhilai"],
            "Uttarakhand": ["Dehradun"],
            "Goa": ["Panaji"],
            "Himachal Pradesh": ["Shimla"],
        },
        "banks": ["State Bank of India", "HDFC Bank", "ICICI Bank", "Bank of Baroda", "Canara Bank"],
        "email_domains": ["gmail.com", "yahoo.co.in", "rediffmail.com"],
    },
    "test": {
        "first_names": [
            "Siddharth", "Tanvi", "Omkar", "Ishita", "Pranav", "Mitali", "Yogesh", "Bhavna", "Chetan",
            "Nandini", "Kunal", "Pallavi", "Hemant", "Sneha", "Tushar", "Aarti", "Vinod", "Jyoti",
            "Abhishek", "Komal", "Rohan", "Madhuri",
        ],
        "surnames": [
            "Kapoor", "Malhotra", "Thakur", "Naidu", "Hegde", "Gowda", "Mukherjee", "Ghosh", "Dutta",
            "Sinha", "Tiwari", "Dubey", "Bose", "Kamath", "Shetty", "Chaudhary", "Rathore", "Solanki",
            "Parmar", "Desai",
        ],
        "cores": [
            "Narmada", "Gomti", "Aravali", "Tirumala", "Siddhivinayak", "Chamunda", "Datta", "Girnar",
            "Kanak", "Madhuban", "Nilkanth", "Omkareshwar", "Padmavati", "Rajlaxmi", "Sankalp", "Tulsi",
            "Vaibhav", "Ekta", "Horizon", "Orbit", "Summit", "Crystal", "Elite", "Unique", "Matrix",
        ],
        "brands": [
            "Prabhat", "Sanjeevani", "Kalash", "Mangal", "Chandan", "Hira", "Moti", "Pushpak", "Sitara",
            "Zeal", "Optima", "Quasar", "Radiant", "Sterling",
        ],
        "areas": [
            "Link Road", "Tilak Road", "Subhash Chowk", "Patel Nagar", "Sector 62", "Old Market",
            "Kalyani Nagar", "GIDC Estate", "Bypass Road", "Temple Street", "College Road", "Lake View Road",
            "Indira Colony", "Hospital Road",
        ],
        "buildings": [
            "Narmada Heights", "Silver Oak Plaza", "Pearl Chambers", "Unity House", "Aashirwad Complex",
            "Sagar Arcade",
        ],
        "cities": {
            "Maharashtra": ["Nashik", "Aurangabad", "Kolhapur"],
            "Karnataka": ["Hubballi", "Mangaluru"],
            "Tamil Nadu": ["Madurai", "Tiruchirappalli"],
            "Delhi": ["Delhi"],
            "Gujarat": ["Vadodara", "Rajkot"],
            "Uttar Pradesh": ["Agra", "Varanasi", "Ghaziabad"],
            "West Bengal": ["Durgapur", "Siliguri"],
            "Telangana": ["Warangal", "Nizamabad"],
            "Rajasthan": ["Udaipur", "Kota"],
            "Madhya Pradesh": ["Gwalior", "Jabalpur"],
            "Kerala": ["Kozhikode", "Thrissur"],
            "Punjab": ["Jalandhar", "Patiala"],
            "Haryana": ["Panipat", "Ambala"],
            "Bihar": ["Gaya", "Bhagalpur"],
            "Odisha": ["Rourkela", "Sambalpur"],
            "Andhra Pradesh": ["Guntur", "Nellore"],
            "Assam": ["Dibrugarh", "Jorhat"],
            "Jharkhand": ["Dhanbad", "Bokaro"],
            "Chhattisgarh": ["Bilaspur"],
            "Uttarakhand": ["Haridwar"],
            "Goa": ["Margao"],
            "Himachal Pradesh": ["Solan"],
        },
        "banks": ["Punjab National Bank", "Axis Bank", "Kotak Mahindra Bank", "Union Bank of India"],
        "email_domains": ["outlook.com", "hotmail.com"],
    },
}

# How often each state shows up (big commercial states more often).
STATE_WEIGHTS: dict[str, float] = {
    "Maharashtra": 14, "Gujarat": 9, "Karnataka": 8, "Tamil Nadu": 8, "Delhi": 7, "Uttar Pradesh": 7,
    "West Bengal": 5, "Telangana": 5, "Rajasthan": 4, "Madhya Pradesh": 4, "Kerala": 3, "Punjab": 3,
    "Haryana": 4, "Bihar": 2, "Odisha": 2, "Andhra Pradesh": 3, "Assam": 1.5, "Jharkhand": 1.5,
    "Chhattisgarh": 1.5, "Uttarakhand": 1, "Goa": 1, "Himachal Pradesh": 0.5,
}

# Business-name words per business type (shared: generic words, not identities).
BUSINESS_WORDS: dict[str, list[str]] = {
    "electrical": ["Electricals", "Electric Co.", "Power Solutions", "Electro Agencies", "Switchgear"],
    "hardware": ["Hardware", "Building Materials", "Steel & Cement", "Traders", "Construction Supplies"],
    "fmcg": ["Traders", "Distributors", "Agencies", "Provision Stores", "Wholesale", "Marketing"],
    "it": ["Infotech", "Computers", "Systems", "Technologies", "IT Solutions"],
    "pharma": ["Pharma", "Medicos", "Medical Agencies", "Healthcare", "Drug House"],
    "textiles": ["Textiles", "Garments", "Fabrics", "Creations", "Silk Mills"],
    "auto": ["Auto Spares", "Motors", "Automobiles", "Auto Parts", "Tyres"],
    "furniture": ["Furniture", "Interiors", "Office Systems", "Furnishers"],
    "services": ["Consultants", "Services", "Solutions", "Logistics", "Associates", "Facility Management"],
    "restaurant": ["Restaurant", "Bhojanalaya", "Family Restaurant", "Cafe", "Dhaba", "Kitchen"],
    "retail": ["Super Market", "Mart", "Stores", "General Stores", "Bazaar", "Medical Stores"],
}

LEGAL_SUFFIXES = [
    ("Pvt. Ltd.", "company"), ("Private Limited", "company"), ("Pvt Ltd", "company"), ("Limited", "company"),
    ("LLP", "firm"), ("& Co.", "firm"), ("& Sons", "firm"), ("", "person"), ("", "person"), ("", "firm"),
]


@dataclass
class Party:
    name: str
    entity: str  # company / firm / person
    state: str
    city: str
    address_lines: list[str]
    pin: str
    phone: str
    email: str | None
    contact: str | None = None
    extra: dict = field(default_factory=dict)


class EntityPools:
    """Random entities drawn from one split's pool."""

    def __init__(self, split: str):
        if split not in _POOLS:
            raise ValueError(f"unknown split {split!r}")
        self.split = split
        self.p = _POOLS[split]
        self.states = [s for s in STATE_WEIGHTS if s in self.p["cities"]]
        self.state_w = [STATE_WEIGHTS[s] for s in self.states]

    # --- people -------------------------------------------------------------------------------------
    # In the train split about half of all names are generated pseudo names (gst.pseudo), so the model learns
    # to copy names instead of recalling them. The test split draws only from its fixed pools, with exactly the
    # same random calls as before, so the test sets do not change.
    PSEUDO_RATE = 0.5

    def _pick(self, rng: random.Random, key: str) -> str:
        if self.split == "train" and rng.random() < self.PSEUDO_RATE:
            from . import pseudo
            return pseudo.brand(rng) if key == "brands" else pseudo.word(rng)
        return rng.choice(self.p[key])

    def first_name(self, rng: random.Random) -> str:
        return self._pick(rng, "first_names")

    def person(self, rng: random.Random) -> str:
        first = self.first_name(rng)
        return f"{first} {self._pick(rng, 'surnames')}"

    def surname(self, rng: random.Random) -> str:
        return self._pick(rng, "surnames")

    def brand(self, rng: random.Random) -> str:
        return self._pick(rng, "brands")

    def bank(self, rng: random.Random) -> str:
        return rng.choice(self.p["banks"])

    # --- places -------------------------------------------------------------------------------------
    def state(self, rng: random.Random, exclude: str | None = None) -> str:
        while True:
            s = rng.choices(self.states, weights=self.state_w)[0]
            if s != exclude:
                return s

    def address(self, rng: random.Random, state: str) -> tuple[str, list[str], str]:
        city = rng.choice(self.p["cities"][state])
        pin = f"{rng.choice(PIN_PREFIXES.get(state, [40]))}{rng.randint(0, 9999):04d}"
        area = rng.choice(self.p["areas"])
        kind = rng.random()
        if kind < 0.3:
            line1 = f"Shop No. {rng.randint(1, 120)}, {rng.choice(self.p['buildings'])}"
        elif kind < 0.55:
            line1 = f"Plot No. {rng.randint(1, 400)}{rng.choice(['', '', '-A', '/B', '/2'])}, {area}"
            area = None
        elif kind < 0.75:
            floor = rng.randint(1, 9)
            suffix = {1: "st", 2: "nd", 3: "rd"}.get(floor, "th")
            line1 = f"{floor}{suffix} Floor, {rng.choice(self.p['buildings'])}"
        elif kind < 0.9:
            line1 = f"Gala No. {rng.randint(1, 60)}, Survey No. {rng.randint(10, 450)}"
        else:
            line1 = f"{rng.randint(1, 999)}, {area}"
            area = None
        lines = [line1]
        if area:
            lines.append(area)
        lines.append(f"{city} - {pin}")
        return city, lines, pin

    def phone(self, rng: random.Random) -> str:
        n = f"{rng.choice('6789')}{rng.randint(0, 999999999):09d}"
        style = rng.random()
        if style < 0.4:
            return n
        if style < 0.7:
            return f"+91 {n[:5]} {n[5:]}"
        if style < 0.85:
            return f"+91-{n}"
        return f"0{rng.randint(20, 99)}-{rng.randint(2000000, 2999999)}"

    # --- businesses ---------------------------------------------------------------------------------
    def business(self, rng: random.Random, btype: str, state: str | None = None) -> Party:
        state = state or self.state(rng)
        words = BUSINESS_WORDS.get(btype, BUSINESS_WORDS["fmcg"])
        r = rng.random()
        suffix, entity = rng.choice(LEGAL_SUFFIXES)
        if btype in ("restaurant", "retail"):
            suffix, entity = rng.choice([("", "person"), ("", "firm"), ("Pvt. Ltd.", "company")])
        if r < 0.62:
            prefix = rng.choice(["Shree ", "Shri ", "New ", "", "", "", "", "Sri "])
            core = self._pick(rng, "cores")
            if core.startswith(("Shree", "Sai", "Om")):
                prefix = ""
            name = f"{prefix}{core} {rng.choice(words)}"
        elif r < 0.82:
            sur = self.surname(rng)
            name = rng.choice([f"{sur} Brothers", f"{sur} {rng.choice(words)}", f"{sur} & Associates"])
            if name.endswith("& Associates"):
                suffix = ""
        else:
            first = self.first_name(rng)
            name = f"{first} {rng.choice(words)}"
        if suffix:
            if suffix.startswith("&") and ("&" in name):
                suffix = ""
            name = f"{name} {suffix}".strip()
        city, lines, pin = self.address(rng, state)
        email = None
        if rng.random() < 0.7:
            handle = "".join(ch for ch in name.lower().split()[0] if ch.isalnum())[:12] or "accounts"
            if rng.random() < 0.5:
                email = f"{rng.choice(['accounts', 'sales', 'info', 'billing'])}@{handle}{rng.choice(['.in', '.com', '.co.in'])}"
            else:
                email = f"{handle}{rng.randint(1, 99)}@{rng.choice(self.p['email_domains'])}"
        return Party(
            name=name, entity=entity, state=state, city=city, address_lines=lines, pin=pin,
            phone=self.phone(rng), email=email, contact=self.person(rng),
        )

    def consumer(self, rng: random.Random, state: str) -> Party:
        city, lines, pin = self.address(rng, state)
        return Party(
            name=self.person(rng), entity="person", state=state, city=city, address_lines=lines, pin=pin,
            phone=self.phone(rng), email=None,
        )


def all_pool_strings(split: str) -> set[str]:
    """Every distinctive string in a pool (used by tests to check train/test disjointness)."""
    p = _POOLS[split]
    out = set(p["first_names"]) | set(p["surnames"]) | set(p["cores"]) | set(p["brands"])
    out |= set(p["areas"]) | set(p["buildings"])
    for cities in p["cities"].values():
        out |= set(cities)
    return out
