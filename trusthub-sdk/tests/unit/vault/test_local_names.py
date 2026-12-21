"""Independent invented messages, with no customer directory or model."""

from __future__ import annotations

import pytest

from trusthub.vault import (
    LocalNameResolver,
    PatternResolver,
    SemanticTokenizer,
    SensitivityResolver,
    TokenVault,
)
from trusthub.vault.tokens import TOKEN


def names(text: str) -> list[tuple[str, str]]:
    return [(f.kind, text[f.start:f.end]) for f in LocalNameResolver().find(text)]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Could Zélie O’Renn-Flores review?", "Zélie O’Renn-Flores"),
        ("I told M. de la Fosse today.", "M. de la Fosse"),
        ('Checked in as "Tarrón, Fia J." before noon', "Tarrón, Fia J"),
        ("It was J.R. Sycamore who called.", "J.R. Sycamore"),
        ("We spoke with E\u0301lina İçöz.", "E\u0301lina İçöz"),
        ("Mirela Savic’s order is ready.", "Mirela Savic"),
        ("hi, i'm rowan d'avel", "rowan d'avel"),
        ("Attn: nomei fa-dell", "nomei fa-dell"),
        ("His sister Nyelle called.", "Nyelle"),
        ("Name: Will Ling", "Will Ling"),
        ("Name: May Norelle", "May Norelle"),
        ("[13:21] Kenlie: please check", "Kenlie"),
        ("Staff\nMELERO^SABI^N|staff", "MELERO^SABI^N"),
        ("holder=Arian+Mellan&state=ny", "Arian+Mellan"),
        ("Thanks,\nBalia", "Balia"),
        ("Cliente, me llamo eira solár.", "eira solár"),
    ],
)
def test_people(text: str, value: str) -> None:
    assert names(text) == [("PERSON", value)]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("The order is for Braid & Hide, LLC.", "Braid & Hide, LLC"),
        ("I work at Heather Ridge Bank.", "Heather Ridge Bank"),
        ("Vendor: southern timberworks", "southern timberworks"),
        ("The Bank of Fraelis wrote back.", "Bank of Fraelis"),
        ("Notify Meadow Grove s.r.o. by noon", "Meadow Grove s.r.o"),
        ("One for Vailcrest Industries AG.", "Vailcrest Industries AG"),
        ("We met the team at Hazel and Flint Ltd.", "Hazel and Flint Ltd"),
    ],
)
def test_businesses(text: str, value: str) -> None:
    assert names(text) == [("ORG", value)]


def test_a_company_can_follow_an_introduction() -> None:
    assert names("this is eloise marlow from elder beach ceramics, can i help?") == [
        ("PERSON", "eloise marlow"),
        ("ORG", "elder beach ceramics"),
    ]


def test_parties_and_speakers_are_separate() -> None:
    assert names("kira voss v. mora larkin\nsami: i have it\nsami: thanks") == [
        ("PERSON", "kira voss"),
        ("PERSON", "mora larkin"),
        ("PERSON", "sami"),
        ("PERSON", "sami"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Please call before Friday, March 12.",
        "This is the last day to send it.",
        "Order ID: DS-4782\nDelivery Date: Monday\nStatus: Approved",
        "I'm looking for the customer number.",
        "Send to 82 Alder Creek Road, apt 6.",
        "ACCOUNT SUMMARY\nTOTAL DUE: $75",
        "The part is ready for pickup. Thank you!",
        "Updated the CSV headers. Reference ID is unchanged.",
        "Login failed. Please try again.",
        '{"firstName": null, "lastName": null, "birthDate": null}',
    ],
)
def test_plain_text_and_labels(text: str) -> None:
    assert not names(text)


def test_typed_tokens_repeats_and_reversibility() -> None:
    resolver = LocalNameResolver()
    assert isinstance(resolver, SensitivityResolver)
    assert resolver.classify_fields(["$.contact"]) == {}
    vault = TokenVault()
    tokenizer = SemanticTokenizer(vault, [PatternResolver(strict=True), resolver])
    text = "Send Mira Orvelle a note. Orvelle will call from mira@example.invalid."
    result = tokenizer.tokenize_text(text)
    assert TOKEN.sub(lambda match: match[1], result) == (
        "Send PERSON a note. PERSON will call from EMAIL."
    )
    assert tokenizer.tokenize_text(result) == result
    assert TOKEN.sub(lambda match: vault.value_of(match[0]) or match[0], result) == text


def test_no_cross_document_state_or_default_change() -> None:
    resolver = LocalNameResolver()
    assert list(resolver.find("Zavia Mondell checked in."))
    assert not list(resolver.find("Zavia"))
    text = "We heard Zavia Mondell at noon."
    assert SemanticTokenizer(TokenVault()).tokenize_text(text) == text


def test_patterns_alone_leave_unlisted_names_visible() -> None:
    text = "Please ask Zola Meiriel about Fernleaf & Farrow."
    patterns = PatternResolver(strict=True)
    assert SemanticTokenizer(TokenVault(), [patterns]).tokenize_text(text) == text
    vault = TokenVault()
    tokenizer = SemanticTokenizer(vault, [patterns, LocalNameResolver()])
    cleaned = tokenizer.tokenize_text(text)
    assert TOKEN.sub(lambda match: match[1], cleaned) == "Please ask PERSON about ORG."
    assert TOKEN.sub(lambda match: vault.value_of(match[0]) or match[0], cleaned) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("From: anri kopp\nTo: lina avra\nCc: ruo na", ["anri kopp", "lina avra", "ruo na"]),
        ("please book lio raval for tomorrow", ["lio raval"]),
        ("Lyran | Niko\nReno | Tamara", ["Lyran", "Niko", "Reno", "Tamara"]),
        ("PAX: HEDLUND/LEIKA", ["HEDLUND/LEIKA"]),
        ("next of kin: penni lang", ["penni lang"]),
        ("May I see your ID?", []),
        ("Please send the order to the address on file.", []),
        ("Tell the next visitor to wait until noon.", []),
        ("My teammate Nial spoke to our co-worker Eleri.", ["Nial", "Eleri"]),
        ("Call Will after lunch.", ["Will"]),
        ("The client is Ana Do.", ["Ana Do"]),
        ("I am Nella, from ravenco.", ["Nella", "ravenco"]),
        ("You were reassigned to leah.", ["leah"]),
        ("Make payable to the order of Pondale.", ["Pondale"]),
        ("Please call me Nolwenn.", ["Nolwenn"]),
        ("June works at Redhouse.", ["June", "Redhouse"]),
        ("May replied.", ["May"]),
        ("May was colder than February.", []),
        ("June works for me.", []),
        ("Please call me immediately.", []),
        ("Please call me when you arrive.", []),
        ("Will I receive the invoice?", []),
        ("The user is logged in.", []),
    ],
)
def test_travel_records_and_conversation(text: str, expected: list[str]) -> None:
    assert [value for _, value in names(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "employee_id,given_name,surname,company\r\n331,tu,nimo,opaltide\r\n332,jai,bensa,ferawood",
            [
                ("PERSON", "tu"), ("PERSON", "nimo"), ("ORG", "opaltide"),
                ("PERSON", "jai"), ("PERSON", "bensa"), ("ORG", "ferawood"),
            ],
        ),
        (
            'Contact;Role;Company\n"dunne, ky";clerk;willow press',
            [("PERSON", "dunne, ky"), ("ORG", "willow press")],
        ),
        ("ref\tpayee\torganization\n5\tlu\tP2Q", [("PERSON", "lu"), ("ORG", "P2Q")]),
        ("Account status,Amount,Name\npaid,20,mélia", [("PERSON", "mélia")]),
        (
            '{"name": "céline", "employer": "dulcimer glass"}',
            [("PERSON", "céline"), ("ORG", "dulcimer glass")],
        ),
        ("<given-name>nai</given-name>", [("PERSON", "nai")]),
        (
            "firstName=zuni&lastName=tell&companyName=pomar",
            [("PERSON", "zuni"), ("PERSON", "tell"), ("ORG", "pomar")],
        ),
        ("Name: Will", [("PERSON", "Will")]),
        ("Patient #2\nHILO", [("PERSON", "HILO")]),
        ("ARLO: Is it here?\nMEL: Still looking.", [("PERSON", "ARLO"), ("PERSON", "MEL")]),
        ("Did nirra sign today?", [("PERSON", "nirra")]),
        ("Parties:\nduru lomax / jax lomax", [("PERSON", "duru lomax"), ("PERSON", "jax lomax")]),
        ("12:04 rai > still waiting", [("PERSON", "rai")]),
        ("21:44\tsyl\tall good", [("PERSON", "syl")]),
        (
            "Attendee Name;Location;Date\nlia;main;Wed\nATTENDEE NAME;location;date\nsu;east;Fri",
            [("PERSON", "lia"), ("PERSON", "su")],
        ),
        ("manager.name,legal employer,id\r\nzy,clove,2", [("PERSON", "zy"), ("ORG", "clove")]),
        ("<passenger_name>mi do</passenger_name>", [("PERSON", "mi do")]),
        (
            '{"secondary contact":"elme","employer.name":"June Ltd."}',
            [("PERSON", "elme"), ("ORG", "June Ltd.")],
        ),
        ("Contact First Name: heba\nContact Last Name: lo", [("PERSON", "heba"), ("PERSON", "lo")]),
        (
            'Owner="  teo  "\nCompany: Rain Ltd.\nApproved By: Ellin B.',
            [("PERSON", "teo"), ("ORG", "Rain Ltd."), ("PERSON", "Ellin B.")],
        ),
    ],
)
def test_name_context_and_exact_offsets(text: str, expected: list[tuple[str, str]]) -> None:
    assert names(text) == expected
    vault = TokenVault()
    tokenizer = SemanticTokenizer(vault, [LocalNameResolver()])
    cleaned = tokenizer.tokenize_text(text)
    assert TOKEN.sub(lambda match: vault.value_of(match[0]) or match[0], cleaned) == text
    assert all(value not in TOKEN.sub(" ", cleaned) for _, value in expected)


@pytest.mark.parametrize(
    "text",
    [
        "Name: not supplied\nCompany: N/A",
        "Employee ID\tCustomer ID\tRef\nTT\tLL\t3934",
        "STATUS: REJECTED\nWARNING: No exceptions.",
        "The cardholder is unavailable.",
        "{'name': 'unknown', 'employer': 'pending'}",
        'First Name,Last Name\n"bad,quoted',
        "Serial number: AA166\nOrg ID: 152",
        "Please tell me the total.",
        "File name: revised draft\nProduct name: Orbital Launch",
        "First Name,Last Name\nFirst Name,Last Name",
        "owner,assignee,ref\nunassigned,system,C3\nnot set,none,A4",
        '{"owner":"unassigned","manager":"N/A"}',
        '{"company":"system","approved_by":"not yet reviewed"}',
        "Assigned to: the team\nContact: no one",
        "Owner: to be determined",
        "Member profile\nStatus: closed",
    ],
)
def test_field_labels_placeholders_and_prose(text: str) -> None:
    assert not names(text)


def test_field_context_stops_at_blank_lines_and_document_boundaries() -> None:
    resolver = LocalNameResolver()
    text = "given_name,org\nky,selco\n\nra,opti"
    assert [text[f.start:f.end] for f in resolver.find(text)] == ["ky", "selco"]
    assert not list(resolver.find("hi,there"))
