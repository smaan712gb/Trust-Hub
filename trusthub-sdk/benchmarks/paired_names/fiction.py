"""Fictional calibration examples. {person} and [organization]."""

import re

PRACTICE = [
    "{helen}: did you get that quote?\n{quinn}: I've got it\n{helen}: okay can you forward it",
    "07:45 {jerome} takes the desk\n07:50 {mo} logs in\n08:40 check-in on the west wing",
    "Team room\n{Reiko T.} 12:39 we have approval\n{Ed} 12:40 thanks",
    "13:45:10 {Harriet} at reception\n13:46:50 {minh} returns from break",
    "dm from {pim}: no point, i talked to {hassan} already",
    "participants: {sloan} | {alex} | {niko}\nnotes due tmrw",
    "Mobile transcript: hey {leo}, {mireya} here, checking in about "
    "your van. can {ursula} do wednesday?",
    "voicemail - uh this is {dwayne} with [delta square removals]. i owe {tobias} a call",
    "Hi {Farah} and {Liz}, will {Graeme} sign off before lunch?\nBest, {Kiran}",
    "thx, see you at noon.\n - {orlando}",
    "payment ref is on your invoice. let me know when it arrives\n{mackenzie}",
    "her last name is {huynh}, sorry, i'd written {huyn} down",
    "vet says {Jim} (owner) can collect after 6. Tell {Eli}.",
    "Witness one ({Karl}, 26) saw the bike, witness two ({Kit}) wasn't sure.",
    "{Bea} {Soria}'s name is shown as {B. Soria} on the manifest.",
    "handing this to {floyd}. {cora} should have the backstory",
    "caller {sakina} from [lowland pie company] left a message for {sara klein}",
    "ask {petra} or {anton} if [blue antler events] is a current vendor",
    "Been with [oak knot plumbing] since 2016, moved to dispatch last week",
    "Attn: {nori}, [fischer und sohn fensterbau], re open invoices",
    "Date,Client,Rep\n02-09,[Gorseway Optical],{R. Shore}\n03-01,[Foundry & Finch],{Yu-Lin Lo}",
    "Organization | Bill to | total\n[Metro Crane Rental] | {Cyrus "
    "Pell} | $14.00\n[Open Leaf School] | {Lee Cho} | $7.50",
    "Billed to [Greenfoot Walkers Ltd.], terms net 14",
    "03/07  [Harvest Row Carpets]    PAID\n03/22  [Lake Grove Hotel]    DUE",
    "Contact for [Coral Industrial Supply]: {Dory Evers}, requests PO by fax",
    "Invoice 7810\nCost center: landscaping\nSupplier: [A&B Quality Paving]\nOrder: 80 linear feet",
    "on behalf of [meridian property management], {fiona coates} calling back",
    "workplace: [rollins and gull glass]. ask for {walt}, {janine} has the day off",
    "Hi there, can we move it to next week?\nThanks",
    "NOTES\nplan: call home tomorrow\nstatus: waiting\npriority: medium",
    "address: check file\nphone: no record\nname: not given\nassignment: pending",
    "09:26 scheduled maintenance\n11:29 normal operation restored\n11:35 monitor queue",
    "Total $820\n12:00 Open to the public\n13:00 Break for lunch\n14:00 Inspection",
    "Thu: delivery\nFri: returns\nSat: store closed",
    "ref: monthly report\nsubject: annual leave\ntime: after lunch",
    "Confirm: yes\nPaid: no\nOther: n/a\nSigned: not required",
    "The person who called earlier is not a member. Send the form to the office by mail.",
    "work - filing and storage; hours - days; location - outside",
    "Line 4\tTechnical Support\t2 h\nLine 5\tFuel Charge\t11 gal",
    "No response.\n- follow up\n- schedule inspection\n- close out",
    "Order for two large coffees and a bottle of still water. Please use the loading dock.",
    "hi team. it's been a rough week, call me back if you get a chance.",
]


def unpack(line):
    tokens = []
    pos = 0
    values = []
    for m in re.finditer(r"\{[^{}]+\}|\[[^\[\]]+\]", line):
        tokens.append(line[pos : m.start()])
        value = m[0][1:-1]
        i = sum(map(len, tokens))
        values.append((i, i + len(value), "PERSON" if m[0][0] == "{" else "ORG"))
        tokens.append(value)
        pos = m.end()
    tokens.append(line[pos:])
    return "".join(tokens), values
