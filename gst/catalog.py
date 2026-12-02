"""Products and services with HSN/SAC codes and date-dependent GST rates.

GST 2.0 (effective 22 Sep 2025) moved most goods out of the 12% and 28% slabs into 5% and 18%, and introduced a
40% rate for a few luxury / sin goods. Each item carries its rate before and after the change; the generator
picks the rate from the invoice date. Rates are illustrative per HSN, good enough for realistic training data,
not a tax reference.

Items are split into train and test by position (every 3rd item of each business type is test-only), so test
invoices contain products never seen in training.
"""
from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass

GST2_DATE = dt.date(2025, 9, 22)

# qty kinds: "int" small integers, "bulk" larger integers, "dec" fractional (kg, m, L), "one" usually 1,
# "hours" service hours, "months" 1-3
@dataclass(frozen=True)
class Item:
    name: str
    hsn: str
    old_rate: float | None  # None = not sold before GST 2.0 in our data (e.g. had compensation cess)
    new_rate: float
    unit: str
    lo: float
    hi: float
    specs: tuple[str, ...] = ()
    qty: str = "int"
    rule: str | None = None  # "garment": rate depends on price

    def rate_on(self, date: dt.date, price: float) -> float:
        if self.rule == "garment":
            if date >= GST2_DATE:
                return 5 if price <= 2500 else 18
            return 5 if price <= 1000 else 12
        if date >= GST2_DATE or self.old_rate is None:
            return self.new_rate
        return self.old_rate

    def available_on(self, date: dt.date) -> bool:
        return self.old_rate is not None or self.rule == "garment" or date >= GST2_DATE


I = Item  # short alias for the tables below

CATALOG: dict[str, list[Item]] = {
    "electrical": [
        I("Copper Wire", "8544", 18, 18, "Coil", 900, 4500, ("1.0 sq mm 90 m", "1.5 sq mm 90 m", "2.5 sq mm 90 m", "4.0 sq mm 90 m")),
        I("Modular Switch", "8536", 18, 18, "Pcs", 25, 180, ("6A 1-Way", "16A 1-Way", "6A 2-Way"), "bulk"),
        I("MCB", "8536", 18, 18, "Pcs", 150, 900, ("SP 16A C-Curve", "DP 32A C-Curve", "SP 32A B-Curve")),
        I("Water Heater", "8516", 18, 18, "Nos", 3500, 12000, ("15 L Storage", "25 L Storage", "3 L Instant")),
        I("Ceiling Fan", "8414", 18, 18, "Nos", 1400, 4800, ("1200 mm", "900 mm BLDC", "1400 mm")),
        I("Distribution Board", "8537", 18, 18, "Nos", 800, 3500, ("4-Way SPN", "8-Way TPN", "12-Way SPN")),
        I("PVC Conduit Pipe", "3917", 18, 18, "Pcs", 45, 160, ("20 mm 3 m", "25 mm 3 m"), "bulk"),
        I("Air Conditioner", "8415", 28, 18, "Nos", 28000, 52000, ("1.5 Ton 3 Star Split", "1 Ton 5 Star Inverter")),
        I("Insulation Tape", "3919", 18, 18, "Roll", 12, 45, ("18 mm x 8 m", "Black 19 mm"), "bulk"),
        I("Extension Board", "8536", 18, 18, "Pcs", 220, 950, ("4 Socket 2 m", "6 Socket with Surge")),
        I("Exhaust Fan", "8414", 18, 18, "Nos", 900, 2600, ("150 mm", "250 mm Metal")),
        I("Armoured Cable", "8544", 18, 18, "Mtr", 95, 420, ("4 Core 6 sq mm", "3.5 Core 25 sq mm"), "dec"),
    ],
    "hardware": [
        I("Cement", "2523", 28, 18, "Bag", 340, 430, ("OPC 53 Grade 50 kg", "PPC 50 kg", "OPC 43 Grade 50 kg"), "bulk"),
        I("TMT Bar", "7214", 18, 18, "Kg", 52, 72, ("Fe 500D 12 mm", "Fe 550 16 mm", "Fe 500 8 mm"), "dec"),
        I("Wall Putty", "3214", 18, 18, "Bag", 650, 1000, ("40 kg White", "20 kg")),
        I("River Sand", "2505", 5, 5, "Ton", 900, 1600, ("Washed", "Fine Grade"), "dec"),
        I("Emulsion Paint", "3209", 18, 18, "Bucket", 2500, 7000, ("Interior 20 L", "Exterior 10 L", "Interior 10 L")),
        I("PVC Pipe", "3917", 18, 18, "Pcs", 150, 900, ("4 inch 6 m SWR", "1 inch 3 m", "2 inch 6 m")),
        I("Ceramic Floor Tiles", "6907", 18, 18, "Box", 450, 1200, ("600x600 mm Glossy", "300x300 mm Matt")),
        I("Binding Wire", "7217", 18, 18, "Kg", 70, 95, ("18 Gauge", "20 Gauge"), "dec"),
        I("Plywood", "4412", 18, 18, "Sheet", 1400, 3800, ("18 mm BWP 8x4", "12 mm MR 8x4")),
        I("Door Hinges", "8302", 18, 18, "Pair", 40, 180, ("4 inch SS", "5 inch MS"), "bulk"),
        I("Wash Basin", "6910", 18, 18, "Nos", 1800, 6500, ("Wall Hung", "Table Top")),
        I("GI Wire Mesh", "7314", 18, 18, "Roll", 1200, 4200, ("4 ft x 50 ft", "3 ft x 30 ft")),
    ],
    "fmcg": [
        I("Basmati Rice", "1006", 5, 5, "Bag", 1800, 3800, ("25 kg", "10 kg")),
        I("Sugar", "1701", 5, 5, "Kg", 38, 46, ("M-30",), "dec"),
        I("Refined Sunflower Oil", "1512", 5, 5, "Tin", 1600, 2300, ("15 L",)),
        I("Tea", "0902", 5, 5, "Pkt", 120, 520, ("500 g", "1 kg", "250 g"), "bulk"),
        I("Glucose Biscuits", "1905", 18, 5, "Box", 280, 600, ("24 x 100 g", "12 x 200 g")),
        I("Toilet Soap", "3401", 18, 5, "Box", 320, 900, ("100 g x 48", "75 g x 72")),
        I("Shampoo", "3305", 18, 5, "Box", 450, 1500, ("180 ml x 24", "Sachet x 16 Strips")),
        I("Toothpaste", "3306", 18, 5, "Box", 600, 1800, ("150 g x 24", "100 g x 36")),
        I("Cow Ghee", "0405", 12, 5, "Tin", 6500, 9500, ("15 kg",)),
        I("Aerated Soft Drink", "2202", None, 40, "Case", 380, 720, ("600 ml x 24 PET", "250 ml x 30 Can")),
        I("Milk Chocolate", "1806", 18, 5, "Box", 450, 1200, ("24 x 50 g", "12 x 100 g")),
        I("Namkeen Bhujia", "2106", 12, 5, "Box", 380, 900, ("400 g x 20", "1 kg x 10")),
        I("Wheat Atta", "1101", 5, 5, "Bag", 380, 1900, ("10 kg", "50 kg")),
        I("Toor Dal", "0713", 5, 5, "Kg", 110, 180, ("Unpolished",), "dec"),
        I("Detergent Powder", "3402", 18, 18, "Bag", 350, 1400, ("1 kg x 12", "5 kg")),
        I("Instant Coffee", "2101", 18, 5, "Jar", 180, 650, ("100 g", "200 g")),
    ],
    "it": [
        I("Laptop", "8471", 18, 18, "Nos", 38000, 95000, ("Core i5 16GB 512GB SSD 14 inch", "Ryzen 7 16GB 1TB SSD 15.6 inch")),
        I("Desktop Computer", "8471", 18, 18, "Nos", 32000, 70000, ("Core i7 16GB 1TB SSD", "Core i3 8GB 512GB SSD")),
        I("LED Monitor", "8528", 18, 18, "Nos", 7500, 22000, ("24 inch FHD", "27 inch QHD")),
        I("LED Television", "8528", 28, 18, "Nos", 25000, 68000, ("43 inch 4K", "55 inch 4K Smart")),
        I("Laser Printer", "8443", 18, 18, "Nos", 9000, 32000, ("Mono A4 Duplex", "Colour MFP A4")),
        I("Keyboard Mouse Combo", "8471", 18, 18, "Set", 900, 2500, ("Wireless", "USB Wired")),
        I("Wi-Fi Router", "8517", 18, 18, "Nos", 1500, 8500, ("Dual Band AC1200", "Mesh AX3000")),
        I("Network Switch", "8517", 18, 18, "Nos", 2500, 14000, ("24 Port Gigabit", "8 Port PoE")),
        I("Online UPS", "8504", 18, 18, "Nos", 6500, 28000, ("1 kVA", "3 kVA")),
        I("Toner Cartridge", "8443", 18, 18, "Nos", 1800, 6500, ("Black 2500 Pages", "Cyan High Yield")),
        I("External SSD", "8523", 18, 18, "Nos", 4500, 12000, ("1 TB USB-C", "2 TB USB 3.2")),
        I("CAT6 Cable", "8544", 18, 18, "Box", 5500, 9500, ("305 m", "305 m Outdoor")),
    ],
    "pharma": [
        I("Paracetamol Tablets", "3004", 12, 5, "Box", 150, 320, ("650 mg 10x15", "500 mg 10x10")),
        I("Amoxicillin Capsules", "3004", 12, 5, "Box", 220, 480, ("500 mg 10x10",)),
        I("Cough Syrup", "3004", 12, 5, "Bottle", 85, 180, ("100 ml", "60 ml"), "bulk"),
        I("Insulin Injection", "3004", 5, 5, "Vial", 350, 900, ("10 ml 40 IU",)),
        I("Vitamin D3 Sachet", "3004", 12, 5, "Box", 180, 420, ("60K IU x 10",)),
        I("Surgical Gloves", "4015", 12, 5, "Box", 300, 850, ("Latex Size 7.5 x 50 Pairs",)),
        I("Hand Sanitizer", "3808", 18, 18, "Bottle", 90, 450, ("500 ml", "5 L Can"), "bulk"),
        I("Digital Thermometer", "9025", 18, 5, "Nos", 120, 450, ("Flexible Tip",)),
        I("Glucometer Test Strips", "3822", 12, 5, "Box", 600, 1200, ("50 Strips",)),
        I("Crepe Bandage", "3005", 12, 5, "Box", 240, 650, ("10 cm x 4 m x 10 Rolls",)),
        I("Antacid Gel", "3004", 12, 5, "Bottle", 95, 210, ("200 ml",), "bulk"),
        I("Face Mask N95", "6307", 5, 5, "Box", 250, 900, ("20 Pcs",)),
    ],
    "textiles": [
        I("Cotton Shirting Fabric", "5208", 5, 5, "Mtr", 120, 380, ("58 inch Plain", "Check 44 inch"), "dec"),
        I("Polyester Suiting Fabric", "5407", 5, 5, "Mtr", 180, 450, ("60 inch Grey",), "dec"),
        I("Men's Cotton Shirt", "6205", None, 5, "Pcs", 450, 1800, ("Full Sleeve", "Half Sleeve"), "bulk", "garment"),
        I("Ladies Kurti", "6204", None, 5, "Pcs", 400, 2200, ("Printed Rayon", "Cotton Embroidered"), "bulk", "garment"),
        I("Cotton Saree", "5208", 5, 5, "Pcs", 600, 4500, ("Handloom 6.3 m", "Printed 5.5 m")),
        I("Denim Jeans", "6203", None, 5, "Pcs", 700, 2900, ("Slim Fit", "Regular Fit"), "bulk", "garment"),
        I("Bath Towel", "6302", None, 5, "Pcs", 180, 1200, ("Cotton 70x140 cm",), "bulk", "garment"),
        I("Double Bedsheet", "6304", None, 5, "Pcs", 450, 2800, ("with 2 Pillow Covers",), "int", "garment"),
        I("Kids T-Shirt", "6109", None, 5, "Pcs", 180, 650, ("Round Neck",), "bulk", "garment"),
        I("Woollen Shawl", "6214", None, 5, "Pcs", 800, 3800, ("Pashmina Blend",), "int", "garment"),
        I("Silk Fabric", "5007", 5, 5, "Mtr", 650, 1800, ("Pure Mulberry",), "dec"),
        I("Cotton Yarn", "5205", 5, 5, "Kg", 240, 380, ("40s Count",), "dec"),
    ],
    "auto": [
        I("Brake Pad Set", "8708", 28, 18, "Set", 650, 2400, ("Front Disc", "Rear")),
        I("Clutch Plate", "8708", 28, 18, "Nos", 1200, 4500, ("200 mm", "180 mm")),
        I("Car Battery", "8507", 28, 18, "Nos", 4500, 9800, ("12V 35Ah", "12V 65Ah")),
        I("Engine Oil", "2710", 18, 18, "Can", 1200, 3800, ("5W-30 3.5 L", "15W-40 5 L")),
        I("Tyre", "4011", 28, 18, "Nos", 2800, 9500, ("145/80 R12", "185/65 R15 Tubeless")),
        I("Oil Filter", "8421", 18, 18, "Nos", 180, 650, ("Spin-on",)),
        I("Spark Plug", "8511", 28, 18, "Nos", 120, 450, ("Iridium", "Copper Core"), "bulk"),
        I("Headlight Assembly", "8512", 28, 18, "Nos", 1500, 6500, ("LH", "RH")),
        I("Wiper Blade", "8512", 28, 18, "Pair", 350, 950, ("22 inch + 16 inch",)),
        I("Radiator Coolant", "3820", 18, 18, "Ltr", 250, 600, ("Ready Mix Green",), "dec"),
        I("Shock Absorber", "8708", 28, 18, "Nos", 1400, 5200, ("Front Gas Filled",)),
        I("Air Filter", "8421", 18, 18, "Nos", 240, 900, ("Panel Type",)),
    ],
    "furniture": [
        I("Ergonomic Office Chair", "9401", 18, 18, "Nos", 4500, 16000, ("High Back Mesh", "Mid Back")),
        I("Workstation Table", "9403", 18, 18, "Nos", 6500, 22000, ("4 Seater Linear", "L-Shape 1500 mm")),
        I("Steel Almirah", "9403", 18, 18, "Nos", 9000, 24000, ("78 inch 4 Shelf",)),
        I("Conference Table", "9403", 18, 18, "Nos", 18000, 65000, ("10 Seater", "6 Seater")),
        I("Visitor Chair", "9401", 18, 18, "Nos", 1800, 5500, ("Cantilever",)),
        I("Filing Cabinet", "9403", 18, 18, "Nos", 7000, 18000, ("4 Drawer Steel",)),
        I("Box File", "4820", 18, 18, "Pcs", 60, 180, ("Foolscap",), "bulk"),
        I("Sofa Set", "9401", 18, 18, "Set", 22000, 85000, ("3+1+1 Seater",)),
        I("Mattress", "9404", 18, 18, "Nos", 6500, 28000, ("Queen 6 inch", "King 8 inch")),
        I("Compactor Storage", "9403", 18, 18, "Nos", 45000, 120000, ("Mobile 6 Bay",)),
        I("Ball Pen", "9608", 18, 18, "Box", 50, 250, ("Blue x 50",), "bulk"),
        I("Bookshelf", "9403", 18, 18, "Nos", 3500, 12000, ("5 Tier Engineered Wood",)),
    ],
    "services": [
        I("IT Consulting Services", "998313", 18, 18, "Hrs", 1500, 4500, (), "hours"),
        I("Annual Maintenance Contract", "998719", 18, 18, "Nos", 8000, 90000, ("Computers & Printers", "Air Conditioners", "Lifts"), "one"),
        I("Software Development", "998314", 18, 18, "Hrs", 1200, 3500, (), "hours"),
        I("Goods Transport Charges", "996511", 5, 5, "Trip", 6500, 45000, (), "one"),
        I("Cloud Hosting Charges", "998315", 18, 18, "Month", 2500, 45000, (), "months"),
        I("Courier Charges", "996812", 18, 18, "Nos", 80, 1500, (), "bulk"),
        I("Legal Consultation Fees", "998212", 18, 18, "Nos", 5000, 75000, (), "one"),
        I("Hotel Accommodation", "996311", 12, 5, "Night", 2200, 7400, ("Deluxe Room", "Executive Room"), "int"),
        I("Accounting and Audit Fees", "998221", 18, 18, "Nos", 15000, 150000, (), "one"),
        I("Digital Marketing Services", "998361", 18, 18, "Month", 15000, 120000, (), "months"),
        I("Housekeeping Services", "998533", 18, 18, "Month", 25000, 180000, (), "months"),
        I("Office Space Rent", "997212", 18, 18, "Month", 25000, 250000, (), "months"),
        I("Event Management Services", "998596", 18, 18, "Nos", 25000, 350000, (), "one"),
        I("Manpower Supply Services", "998519", 18, 18, "Month", 30000, 220000, (), "months"),
        I("Software Subscription", "997331", 18, 18, "Nos", 2000, 60000, ("Annual Licence", "Per User"), "int"),
        I("Security Services", "998525", 18, 18, "Month", 30000, 200000, (), "months"),
    ],
}

# Restaurant menu: restaurant service (SAC 996331) at 5%; no HSN is printed per line on restaurant bills.
MENU: dict[str, list[tuple[str, int, int]]] = {
    "train": [
        ("Paneer Butter Masala", 220, 340), ("Dal Makhani", 180, 280), ("Butter Naan", 45, 75),
        ("Tandoori Roti", 25, 40), ("Veg Biryani", 180, 290), ("Chicken Biryani", 240, 380),
        ("Masala Dosa", 90, 160), ("Idli Sambar", 60, 110), ("Cold Coffee", 110, 180),
        ("Fresh Lime Soda", 70, 120), ("Gulab Jamun", 60, 110), ("Veg Manchurian", 160, 240),
        ("Hakka Noodles", 150, 230), ("Jeera Rice", 120, 190), ("Masala Chai", 25, 50),
        ("Chole Bhature", 120, 190), ("Pav Bhaji", 110, 180), ("Veg Thali", 180, 320),
    ],
    "test": [
        ("Kadai Paneer", 230, 350), ("Mutton Rogan Josh", 340, 520), ("Garlic Naan", 55, 90),
        ("Fish Curry", 280, 460), ("Mango Lassi", 90, 150), ("Filter Coffee", 35, 70),
        ("Chicken Tikka", 260, 420), ("Tomato Soup", 110, 170), ("Rasmalai", 90, 150),
        ("Misal Pav", 80, 140), ("Paneer Tikka", 240, 360), ("Lemon Rice", 110, 170),
    ],
}

RETAIL_TYPES = ["fmcg", "pharma", "electrical", "textiles"]
GOODS_TYPES = ["electrical", "hardware", "fmcg", "it", "pharma", "textiles", "auto", "furniture"]


def items_for(btype: str, split: str) -> list[Item]:
    """Items of a business type available to a split (every 3rd item is test-only)."""
    items = CATALOG[btype]
    if split == "test":
        return [it for i, it in enumerate(items) if i % 3 == 2]
    return [it for i, it in enumerate(items) if i % 3 != 2]


def menu_for(split: str) -> list[tuple[str, int, int]]:
    return MENU["test" if split == "test" else "train"]


def sample_qty(rng: random.Random, item: Item) -> float:
    kind = item.qty
    if kind == "one":
        return 1 if rng.random() < 0.85 else rng.randint(2, 4)
    if kind == "hours":
        return rng.choice([rng.randint(2, 40), rng.randint(40, 160), rng.choice([8, 16, 24, 40])])
    if kind == "months":
        return rng.choices([1, 2, 3, 6, 12], weights=[70, 8, 12, 5, 5])[0]
    if kind == "dec":
        if item.unit in ("Kg",) and item.lo < 100:
            return round(rng.uniform(25, 2500), rng.choice([0, 1, 2]))
        if item.unit == "Ton":
            return round(rng.uniform(2, 40), rng.choice([1, 2]))
        return round(rng.uniform(1.5, 250), rng.choice([1, 2]))
    if kind == "bulk":
        return rng.choice([rng.randint(5, 60), rng.randint(10, 500), rng.choice([10, 20, 25, 50, 100, 200])])
    # "int"
    return rng.choices(
        [rng.randint(1, 5), rng.randint(5, 25), rng.randint(25, 120)], weights=[55, 35, 10]
    )[0]


def sample_price(rng: random.Random, lo: float, hi: float) -> float:
    p = rng.uniform(lo, hi)
    r = rng.random()
    if r < 0.45:
        return float(round(p))
    if r < 0.65:
        return float(round(p / 5) * 5) or float(round(p))
    if r < 0.8:
        return float(round(p / 10) * 10) or float(round(p))
    return round(p, 2)
