"""Parser checks for Firecrawl markdown. No network."""
from live_listings import (
    clean_address,
    clean_title,
    merge_rows,
    parse_dkk,
    parse_kkik_detail,
    parse_kkik_index,
    parse_pks_detail,
    parse_pks_index,
    parse_sdk_building,
    parse_sdk_search,
    place_queries,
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
    glued = parse_sdk_building(
        "NameFortunen NordBuild year2022MunicipalityLyngby-Taarbæk\n\n"
        "1-room tenancies 20 m2, 4100 kr.\n\n"
        "| [Akademivej 1E 5. 4, 2800 Lyngby](https://mit.s.dk/studiebolig/tenancy/1/) |",
        "https://mit.s.dk/studiebolig/building/353909/",
    )
    assert glued["title"] == "Fortunen Nord"
    assert glued["address"] == "Akademivej 1E, 2800 Lyngby"
    assert glued["monthly_rent_dkk"] == 4100
    deposit = parse_sdk_building(
        "NameFortunen NordMunicipalityLyngby-Taarbæk\n\n"
        "indskud på ca. 30.000 kr.\n\n"
        "1-room tenancies 49-50 m2, 4960-6109 kr.\n\n"
        "| [Akademivej 1E 5. 4, 2800 Lyngby](https://mit.s.dk/studiebolig/tenancy/1/) |",
        "https://mit.s.dk/studiebolig/building/353909/",
    )
    assert deposit["monthly_rent_dkk"] == 4960


def test_merge_keeps_sources_missing_from_a_later_scrape():
    previous = [
        {"url": "https://pks.dk/a", "source": "pks.dk", "title": "PKS"},
        {"url": "https://mit.s.dk/studiebolig/building/170/", "source": "s.dk", "title": "Højhuset"},
    ]
    fresh = [{"url": "https://pks.dk/a", "source": "pks.dk", "title": "PKS new"}]
    merged = {row["url"]: row["title"] for row in merge_rows(previous, fresh)}
    assert merged["https://pks.dk/a"] == "PKS new"
    assert merged["https://mit.s.dk/studiebolig/building/170/"] == "Højhuset"


def test_place_queries_drop_dorm_name_and_unit():
    assert clean_title("Fortunen NordBuild year2022") == "Fortunen Nord"
    assert clean_address("Haraldslundvej 38, vær. 99, 2800 Kgs. Lyngby") == (
        "Haraldslundvej 38, 2800 Kgs. Lyngby"
    )
    assert clean_address(
        "Rævehøjvej 36, ved kollegiets hovedindgang, 2800 Kgs. Lyngby"
    ) == "Rævehøjvej 36, 2800 Kgs. Lyngby"
    assert clean_address("Lundtoftegårdsvej 5 7 746, 2800 Kongens Lyngby") == (
        "Lundtoftegårdsvej 5, 2800 Kongens Lyngby"
    )
    assert clean_address("Sømoseparken 80 st. vær. 33, 2750 Ballerup") == (
        "Sømoseparken 80, 2750 Ballerup"
    )
    assert clean_address("Kollegiebakken 9, 2800 Kgs. Lyngby") == (
        "Kollegiebakken 9, 2800 Kgs. Lyngby"
    )
    queries = place_queries(
        "Kampsax Kollegiet",
        "Kollegiebakken 9, 2800 Kgs. Lyngby",
        "Kgs. Lyngby",
    )
    assert queries[0] == "Kollegiebakken 9, 2800 Kgs. Lyngby, Denmark"
    cph = place_queries(
        "Signalhuset",
        "Arne Jacobsens Allé 11B, 2300 København S",
        "København S",
    )
    assert "Arne Jacobsens Allé 11B, 2300 København, Denmark" in cph


if __name__ == "__main__":
    test_dkk()
    test_pks()
    test_kkik()
    test_sdk()
    test_place_queries_drop_dorm_name_and_unit()
    test_merge_keeps_sources_missing_from_a_later_scrape()
    print("ok")
