"""Synthetic training examples, independent of the practice set reader."""

import random
import string

LAYOUTS = [
    "The package was signed for by {p} of {o}.",
    "Requested by {p}\nShip via {o}",
    "Please hold the purchase until {o} sends an agent.",
    "The supplier named on the form is {o}.",
    "Signature on file: {p}.",
    "Request for payment | {o} | attention {p}",
    "Please release the duplicate and ask {p} to file it.",
    "During office hours refer visitors to {p} at {o}.",
    "{p} collected the parcel at the north entrance.",
    "Allocated to {o}, received by {p}.",
    "Primary contact = {p} | Client = {o}",
    "Comments from {p} were filed by the desk.",
    "The agency ({o}) will issue a revised quote.",
    "Enclosure for {p}, copied to {o}.",
    "Meeting with {o} has been moved to Friday.",
    "Traveller: {p} / Broker: {o}",
    "Prepared on behalf of {o}.",
    "Payee: {o}; Agent: {p}",
    "I spoke with {p} this morning about the draft.",
    "The vendor {o} needs to issue a new estimate.",
    "Sent by {p}, operations manager, on a weekday.",
    "We handed the keys to {p}.",
    "Enrolled participant — {p}",
    "Please inform {o} that a courier will visit.",
    "Reviewing officer\t{p}\tBranch office",
    "Assigned firm\t{o}\tReturn if undelivered",
    "Customer {p} reports the letter arrived last week.",
    "Our partner for this order is {o} and the clerk is {p}.",
    "Owner name: {p}. Provisional registration only.",
    "{o} accepted the proposed exchange.",
    "The designated clerk at {o} was {p}.",
    "The copy should be brought to {p} directly.",
    "收件人：{p}\n寄送单位：{o}",
    "这份文件经手人为{p}，委托公司为{o}。",
    "客户姓名为{p}。",
    "请交给{o}的{p}签字。",
]

NOTES = [
    "Posted Friday at the East Entrance during Business Hours.",
    "Section {n} describes the New Employee Handbook.",
    "Price Adjustments and Delivery Options",
    "Do not ship after the first weekend in November.",
    "The courier will meet the new manager at the counter.",
    "Product: Red Travel Kit | Manual: Digital Radio Setup",
    "The Remote Archive is open again for normal operation.",
    "Revise the draft before the third working day.",
    "Your copy of the Rental Agreement can be collected here.",
    "Administrator access expires at the end of the week.",
    "Status: Approved for Pickup; Receipt: Ready to Print",
    "Please ask the customer support team for assistance.",
    "Today's theme is Practical Skills for First Time Buyers.",
    "Please read Appendix {n} of the Service Manual.",
    "Install the latest edition of the Desktop Utility.",
    "Room {n} is allocated to Finance and Accounting.",
    "June Release Notes — New Window and Toolbar",
    "First Name | Last Name | Department | Hours Worked",
    "Please keep the customer copy of the Delivery Receipt.",
    "North Window — Open on Friday",
    "订购数量为{n}件，颜色为深空蓝。",
    "此处登记到货日期与外箱件数。",
]


def sequences():
    rng = random.Random(3278029)
    layouts = LAYOUTS
    notes = NOTES
    initial = [
        "Ese",
        "Mino",
        "Ora",
        "Jolya",
        "Rayne",
        "Selvi",
        "Bree",
        "Elio",
        "Iva",
        "Arlan",
        "Delia",
        "Assia",
        "Kiren",
        "Ledi",
        "Joelle",
        "Davi",
        "Enola",
        "Petra",
        "Maron",
        "Tena",
        "Yuri",
    ]
    family = [
        "Farem",
        "Genlo",
        "Vitro",
        "Parel",
        "Vessin",
        "Marso",
        "Kevol",
        "Brunel",
        "Varno",
        "Sorik",
        "Darmis",
        "Pandria",
        "Marlowe",
        "Ralder",
        "Duoro",
        "Kouma",
        "Senlor",
        "Tovan",
        "Cindal",
        "Nevra",
    ]
    left = [
        "Dove",
        "Copper",
        "Elm",
        "Night",
        "Clover",
        "Spring",
        "Laurel",
        "Birch",
        "Slate",
        "Crane",
        "Peak",
        "Maple",
        "Fold",
        "Fern",
        "Ember",
    ]
    right = [
        "Glass",
        "Stone",
        "Chair",
        "Creek",
        "Way",
        "Ridge",
        "Summit",
        "Star",
        "Rock",
        "Lane",
        "Finch",
        "Isle",
        "Tower",
        "Grove",
    ]
    business = [
        "Traders",
        "Courier",
        "Paper",
        "Logistics",
        "Services",
        "Health",
        "Tools",
        "Graphics",
        "Shipping",
        "Foods",
        "Works",
    ]
    endings = [
        " Ltd",
        " LLC",
        " and Co",
        " Inc.",
        " LLP",
        " GmbH",
        ", S.A.",
        " Corporation",
        " Co.",
        " B.V.",
    ]
    bag = []
    for k in range(15):
        for s in layouts:
            a, b = (rng.choice(initial), rng.choice(family))
            p = rng.choice(
                [
                    a + " " + b,
                    a + " " + b,
                    a + " " + b,
                    a + " " + b,
                    a[0] + ". " + b,
                    a + " " + rng.choice(string.ascii_uppercase) + ". " + b,
                    a + " " + b + "-" + rng.choice(family),
                    a[0] + ". " + b[0] + ".",
                    a + " de " + b,
                    a,
                ]
            )
            h, q = (rng.choice(left), rng.choice(right))
            o = rng.choice(
                [
                    h + " " + q,
                    h + " " + q,
                    h + q,
                    h + " & " + q,
                    h + " " + q + " " + rng.choice(business),
                    h + " " + rng.choice(business),
                    h + q + " " + rng.choice(business),
                ]
            )
            if rng.random() < 0.4:
                o += rng.choice(endings)
            if s[0].isascii():
                for v in range(2):
                    if rng.random() < 0.23:
                        if v == 0:
                            p = p.lower()
                        else:
                            o = o.lower()
                    elif rng.random() < 0.13:
                        if v == 0:
                            p = p.upper()
                        else:
                            o = o.upper()
            else:
                p = (
                    rng.choice("罗关宁柏叶章")
                    + rng.choice("宁慧遥仪彰昭")
                    + rng.choice("江竹尧城初玉")
                )
                o = rng.choice(
                    ["桑叶文具", "林间印刷社", "明泉机械厂", "银洲贸易公司", "夕石运输队"]
                )
            raw = s.format(p=p, o=o)
            lab = [
                dict(kind=kind, value=value)
                for name, kind, value in [("p", "PERSON", p), ("o", "ORG", o)]
                if "{" + name + "}" in s
            ]
            if k % 8 == 5 and raw.isascii():
                raw = raw.lower()
                for x in lab:
                    x["value"] = x["value"].lower()
            assert all(x["value"] in raw for x in lab)
            bag.append(dict(text=raw, sensitive=lab))
        for j, s in enumerate(notes):
            raw = s.format(n=rng.randrange(180, 782))
            if k % 5 == 3:
                raw = raw.upper()
            if k % 5 == 2:
                raw = raw.lower()
            if k > 2 and k % 5 not in (2, 3):
                raw = notes[(k + j) % len(notes)].format(n=rng.randrange(32, 780)) + "\n" + raw
            bag.append(dict(text=raw, sensitive=[]))
    unique = {x["text"]: x for x in bag}
    return list(unique.values())


TEMPLATES = [
    ("The contract went to @ in February.", "The chapter opens with @ and ends with a short quiz."),
    ("Our account with @ has just expired.", "Our checklist for @ is on the noticeboard."),
    ("The invoice from @ arrived by courier.", "The paragraph on @ has moved up a page."),
    ("Quote supplied by @.", "Folder marked @."),
    ("Their regular supplier, @, handled the repairs.", "A new section, @, describes the repairs."),
    ("Please ask @ to accept the return.", "Please read @ before using this device."),
    (
        "Send the replacement directly to @, as arranged.",
        "Navigate to @, then select the top option.",
    ),
    ("@ bought our remaining stock.", "@ appears twice in the subject index."),
    ("@ employs two people.", "@ is a category in the library."),
    ("Did @ pay the balance?", "Does @ need a full stop?"),
    ("Company: @", "Menu: @"),
    ("Billed to @ | invoice pending", "Topic: @ | session pending"),
    ("They named @ as their new subcontractor.", "They used @ as an internal heading."),
    ("Kindly telephone @ before accepting delivery.", "Kindly print @ across the first page."),
    ("Please make the cheque payable to @.", "Please change the main label to @."),
    ("The letter names @ as the retailer.", "The leaflet lists @ as an elective module."),
    ("Annex 4: loan made by @", "Annex 4: notes about @"),
    ("We have never received a reply from @.", "We have never removed the label @."),
    ("First vendor\\n@\\nOpen for business", "First chapter\\n@\\nReview questions"),
    ("Licence holder | @ | verified", "View selected | @ | visible"),
    ("Print run authorized by @", "Print run titled @"),
    ("It was @ that signed for the parcel.", "It was @ that appeared on the cover."),
    ("I joined @ two years ago.", "I studied @ two years ago."),
    ("The landlord, @, agreed to this.", "The phrase, @, looks redundant."),
    ("The account is held in the name of @.", "The seminar is held under the title @."),
    ("@ received the statement at noon.", "@ denotes a system preference."),
    ("Every lease was countersigned by @.", "Every edition includes an appendix called @."),
    ("Our only courier is @.", "Our only option is @."),
    ("The warehouse belongs to @.", "The final unit covers @."),
    ("The shop trades as @.", "The article is indexed as @."),
    ("Employer of record — @", "Subject of lesson — @"),
    ("Find out whether @ will ship it overseas.", "Find out whether @ is printed in bold."),
    ("Cash transfer to @ approved.", "Copy the title @ exactly."),
    ("An agent of @ stopped by.", "An overview of @ follows."),
    ("The client chose @ as a guarantor.", "The reader chose @ as a bookmark."),
    (
        "A partnership between our firm and @ was announced.",
        "A comparison between the earlier chapter and @ was added.",
    ),
    (
        "We received the signed quotation. It came from @.",
        "We finished the workbook. It ended with @.",
    ),
    ("The venue was rented by @ for a day.", "The theme was changed to @ for a day."),
    ("This item was made for @.", "This button is labelled @."),
    ("Customer legal name\\t@", "Column heading\\t@"),
    ("Rejected — @ supplied incomplete paperwork.", "Corrected — @ was missing a capital letter."),
    ("The factory that made it is @.", "The module that explains it is @."),
    ("Our purchasing team is negotiating with @.", "Our support team is reorganizing the @ menu."),
    ("A local trader called @ placed the order.", "A public lecture called @ was postponed."),
    ("Is @ still our preferred carrier?", "Is @ still a required course?"),
    ("Next to bid: @.", "Next to read: @."),
    ("The receipt bears the seal of @.", "The recipe appears in the book @."),
    (
        "According to our files, @ acquired the shop.",
        "According to our outline, @ precedes the test.",
    ),
]

WORDS = [
    "Detail",
    "Compass",
    "Anchor",
    "Orange",
    "Reserve",
    "Mosaic",
    "Solid Ground",
    "Quick Start",
    "River House",
    "Remote Handling",
    "Rapid Transit",
    "Cloud Workshop",
    "Modern Paper",
    "Cascade",
    "Harbour Line",
    "Direct Mail",
    "Blue Lantern",
    "Field Safety",
    "Labels and Forms",
    "Daily Practice",
    "Outer Space",
    "Salt and Stone",
    "New Ferry",
    "Autumn Logistics",
    "Dusk Printing",
    "Common Goods",
    "Wide Window",
    "Next Chapter",
    "Morning Shift",
    "Fair Trade",
    "House of Glass",
    "Slow Travel",
    "Office Supplies",
    "Civic Design",
    "Coastal Routes",
    "Final Review",
    "Plain Text",
    "First Response",
    "Blue Horizon",
    "Forest",
]


def _business(pairs, words, cycles, seed):
    r = random.Random(seed)
    out = []
    for i, (pos, neg) in enumerate(pairs):
        for j, word in enumerate(r.sample(words, cycles)):
            if j % 5 == 1:
                word = word.lower()
            if j % 5 == 3:
                word = word.upper()
            for typ, s in [(1, pos), (0, neg)]:
                s = s.replace("\\n", "\n").replace("\\t", "\t")
                assert s.count("@") == 1
                a = s.index("@")
                b = a + len(word)
                t = s.replace("@", word)
                assert t[a:b] == word and t.count(word) == 1
                out.append(
                    dict(
                        text=t,
                        span=(a, b),
                        label=typ,
                        pair=(i, j),
                        sensitive=[dict(kind="ORG", value=word)] if typ else [],
                    )
                )
    assert len(out) == len(set(d["text"] for d in out))
    return out


def business():
    return _business(TEMPLATES, WORDS, 9, 184315)


TOPICS = [
    (
        "The refund credited to your debit card was {x}.",
        "The store will accept returns worth up to {x}.",
    ),
    ("Your severance is {x} before deductions.", "The policy sets a maximum severance of {x}."),
    ("We owe you {x} for shifts worked in May.", "Shift work is advertised at {x} a week."),
    (
        "The cashier moved {x} into my savings account.",
        "Our example assumes an initial savings balance of {x}.",
    ),
    (
        "Our updated offer to resolve the dispute stands at {x}.",
        "Our new store opening offer is {x} per set.",
    ),
    (
        "They agreed to reimburse the claimant {x}.",
        "Applications with claims over {x} require two forms.",
    ),
    (
        "The amount Garnett Design received for the order was {x}.",
        "Garnett Design offers house plans starting at {x}.",
    ),
    (
        "Wire {x} from the trust account to our client.",
        "The bank charges {x} for all overseas wires.",
    ),
    ("Payout on your pension: {x} each month.", "The minimum pension by law is {x}."),
    (
        "She declared additional income of {x} last year.",
        "Median income in the region fell to {x}.",
    ),
    ("Final invoice balance payable by this customer: {x}", "The new billing plan starts at {x}."),
    (
        "Our visitor settled her personal medical bill of {x}.",
        "Outpatient appointments begin at {x}.",
    ),
    (
        "Your disability allowance has changed to {x}.",
        "Councils may allocate up to {x} for this program.",
    ),
    (
        "The advance was {x}, charged against his first salary.",
        "A hypothetical employee makes {x} per year.",
    ),
    ("The court awarded my client damages of {x}.", "The regulations allow damages up to {x}."),
    ("Amount still outstanding on your lease: {x}", "Our rental listings start at {x} per month."),
    ("Our account was overdrawn by {x}.", "Create a demo account with {x} in fake funds."),
    (
        "The bookkeeper wrote off his debt of {x}.",
        "The department reports total public debt of {x}.",
    ),
    (
        "The vendor quoted our team {x} to deliver this order.",
        "The supplier lists the bundle for {x} on the website.",
    ),
    (
        "Please deduct {x} from my pay this Friday.",
        "A discount of {x} applies to all subscriptions.",
    ),
    (
        "She deposited {x} at our north office.",
        "A refundable deposit of {x} is required from all attendees.",
    ),
    (
        "Confidential buying limit on this purchase: {x}",
        "Ordinary shopping orders have a limit of {x}.",
    ),
    ("She accepted a base wage of {x} plus meals.", "The legal minimum wage is {x} per hour."),
    ("I paid {x} in rent to the landlord.", "Rooms to rent from {x}. Pets welcome."),
    ("They sent him a credit note for {x} yesterday.", "Sign up for {x} in trial credits."),
    ("We advanced a new loan of {x} to the buyer.", "The poster shows a sample loan of {x}."),
    (
        "The payout for the damaged bag is {x} for this passenger.",
        "Payouts are capped at {x} per flight.",
    ),
    (
        "Your transaction for {x} was declined by the bank.",
        "Transactions below {x} will be free on weekends.",
    ),
    ("Their confidential transfer amount is {x}.", "Buses accept payment for transfers at {x}."),
    ("Insurance paid the family {x} last month.", "Family insurance costs as little as {x}."),
    ("Total net pay | {x} | paid into your account", "Sponsorship rates | {x} | per quarter"),
    ("This month's take-home total is {x}.", "Ticket price for the whole month is {x}."),
    ("My partner's estate is valued at {x}.", "Property prices in the brochure begin at {x}."),
    ("This driver's payroll deduction is {x}.", "Driver training is on sale for {x}."),
    ("Her tax return lists interest of {x}.", "Assume the tax threshold is {x}."),
    (
        "His bonus of {x} was approved on Monday.",
        "The competition offers a bonus of {x} for first place.",
    ),
    ("Amount to be released to the complainant: {x}", "Admission to the exhibit is {x}."),
    ("His statement shows {x} due immediately.", "A public library card is {x} for nonresidents."),
    ("Her employer must pay her {x} in arrears.", "Example arrears of {x} would incur a 2% fee."),
    ("I have a credit card limit of {x}.", "The standard card comes with up to {x} of credit."),
    ("My bank confirmed her payment of {x}.", "The payment service costs {x} per month."),
    (
        "Your mortgage payment of {x} is past due.",
        "Our mortgage calculator starts with a sample of {x}.",
    ),
    (
        "A payment of {x} is due to this vendor under the signed deal.",
        "An annual membership costs {x} including tax.",
    ),
    ("Amount withheld from gross salary: {x}", "Suggested donation for the open event: {x}"),
    ("We agreed internally to raise our bid to {x}.", "The auction starts at {x} for everyone."),
    (
        "Please book a provision of {x} for the pending settlement.",
        "The historical settlement tour costs {x}.",
    ),
    ("Bonus owed to staff member | {x} | payable", "Standard delivery | {x} | per parcel"),
    ("Total owed by you is {x} including interest.", "Family pass sells for {x} including tax."),
    ("Client received a tax adjustment of {x}.", "Example: the tax on an item at {x} is 7%."),
    ("I was charged {x} on my last bill.", "Users are usually charged {x} annually."),
    (
        "My account shows an outgoing transfer of {x}.",
        "Learn how to transfer a hypothetical {x} using the demo.",
    ),
    (
        "The overdraft fee we charged you was {x}.",
        "The published overdraft fee schedule starts at {x}.",
    ),
    ("Your medical claim was paid at {x}.", "Clinical research grants have a prize of {x}."),
    (
        "The private agreement binds the contractor to pay {x}.",
        "Contractors may apply for a public grant of {x}.",
    ),
    (
        "Total assigned to this patient's copay is {x}.",
        "All appointments carry a flat copay of {x}.",
    ),
    ("The insurer sent you a cheque for {x}.", "The new price list shows {x} before tax."),
    (
        "We credited your wallet with {x} after the reversal.",
        "The bundle price is {x} on our homepage.",
    ),
    ("Balance on his card is {x}.", "The scratch cards sell for {x}."),
    ("Our internal reserve for the case is {x}.", "Public visitors may reserve a seat for {x}."),
    ("My statement reads {x} in fees.", "The monthly service charges are {x} for all plans."),
]


def _amount(rng, index):
    raw = rng.randint(17, 33200)
    n = (
        str(raw),
        f"{raw:,}",
        f"{raw:,}.{rng.randrange(100):02}",
        str(raw % 112 + 5) + "k",
        f"{raw}.40",
    )[index % 5]
    return rng.choice(
        ["$" + n, "GBP " + n, "EUR " + n, "USD " + n, "£" + n, "€" + n, n + " USD", "CAD " + n]
    )


def payments():
    rng = random.Random(1160087)
    rows = []
    for g, pair in enumerate(TOPICS):
        for i in range(7):
            cash = _amount(rng, i)
            for label, t in zip((1, 0), pair, strict=True):
                header = rng.choice(
                    ["", "Note: ", "Check entry 4. ", "Read carefully. ", "Row | ", "Breakdown\n"]
                )
                end = rng.choice(["", " Please confirm.", "\nPage 4", " See above.", " | Notes"])
                raw = header + t.format(x=cash) + end
                if i == 3:
                    raw = raw.upper()
                    value = cash.upper()
                elif i == 2:
                    raw = raw.lower()
                    value = cash.lower()
                else:
                    value = cash
                rows.append(
                    dict(
                        text=raw,
                        sensitive=[dict(kind="AMOUNT", value=value)] if label else [],
                        group=g,
                        candidate=value,
                    )
                )
    return rows
