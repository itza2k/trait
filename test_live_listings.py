"""Parser checks for Firecrawl markdown. No network."""
from live_listings import (
    parse_dkk,
    parse_kkik_detail,
    parse_kkik_index,
    parse_pks_detail,
    parse_pks_index,
    parse_sdk_building,
    parse_sdk_search,
)

PKS_INDEX = """
### Kampsax Kollegiet

#### Afd 65 \\| Kollegiebakken 9

Afstand fra DTU: 1 km

Kollegiet består af 521 enkeltværelser.

[Læs mere på afdelingssiden](https://pks.dk/se-og-soeg-bolig/find-bolig/kollegieside/?key=0_65&StepBack=true)
"""

PKS_DETAIL = """
# Kampsax Kollegiet

| 1 | 17 m2 | 4.385 DKK/mdr. | 13.355 DKK |  | Tilføj 521 |

### Adresse

Kollegiebakken 9

2800 Kgs. Lyngby
"""

KKIK_INDEX = """
### Kagså Kollegiet

**![](https://example.com/pin.png) Gladsaxe**

[Mere om kollegiet](https://mit.kollegierneskontor.dk/PortalFrontEnd/kkikportal/boligsoeger/kollegium/1855)
"""

KKIK_DETAIL = """
No image3.211,00 kr./md

| square\\_foot 19 m² | door\\_front 1 |

No image5.133,00 kr./md

| square\\_foot 52 m² | door\\_front 2 |
"""

SDK_PAGE = """
NameLyngby - HøjhusetMunicipalityLyngby-Taarbæk

1-room tenancies 29-41 m2, 2209-3644 kr.

| [Lundtoftegårdsvej 5, 2800 Kongens Lyngby](https://mit.s.dk/studiebolig/tenancy/8729/) | Area: 29 m2 |
"""

SDK_SEARCH = """
[Højhuset](https://mit.s.dk/studiebolig/building/170/)
[again](https://mit.s.dk/studiebolig/building/170/)
[Fortunen](https://mit.s.dk/studiebolig/building/353909/)
"""


def test_dkk():
    assert parse_dkk("4.385") == 4385
    assert parse_dkk("3.211,00") == 3211
    assert parse_dkk("2209") == 2209


def test_pks():
    rows = parse_pks_index(PKS_INDEX)
    assert rows[0]["title"] == "Kampsax Kollegiet"
    assert rows[0]["address"] == "Kollegiebakken 9"
    assert rows[0]["dtu_km_hint"] == 1.0
    detail = parse_pks_detail(PKS_DETAIL)
    assert detail["monthly_rent_dkk"] == 4385
    assert detail["room_size_m2"] == 17
    assert detail["area"] == "Kgs. Lyngby"
    assert "2800" in detail["address"]


def test_kkik():
    rows = parse_kkik_index(KKIK_INDEX)
    assert rows[0]["title"] == "Kagså Kollegiet"
    assert rows[0]["area"] == "Gladsaxe"
    detail = parse_kkik_detail(KKIK_DETAIL)
    assert detail["monthly_rent_dkk"] == 3211
    assert detail["room_size_m2"] == 19


def test_sdk():
    urls = parse_sdk_search(SDK_SEARCH)
    assert urls == [
        "https://mit.s.dk/studiebolig/building/170/",
        "https://mit.s.dk/studiebolig/building/353909/",
    ]
    row = parse_sdk_building(SDK_PAGE, urls[0])
    assert row["title"] == "Lyngby - Højhuset"
    assert row["monthly_rent_dkk"] == 2209
    assert row["room_size_m2"] == 29
    assert row["area"] == "Kongens Lyngby"


if __name__ == "__main__":
    test_dkk()
    test_pks()
    test_kkik()
    test_sdk()
    print("ok")
