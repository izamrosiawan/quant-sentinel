import time
import xml.etree.ElementTree as ET
from typing import Any

import requests

from src.common.config import SEC_USER_AGENT


def _xml_text(parent: ET.Element | None, path: str, default: str = "") -> str:
    if parent is None:
        return default
    node = parent.find(path)
    if node is None or node.text is None:
        return default
    return node.text.strip()


def _to_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _resolve_role(owner_node: ET.Element | None) -> str:
    title = _xml_text(owner_node, "./reportingOwnerRelationship/officerTitle")
    if title:
        return title
    if _xml_text(owner_node, "./reportingOwnerRelationship/isDirector") in {"1", "true", "True"}:
        return "Director"
    if _xml_text(owner_node, "./reportingOwnerRelationship/isTenPercentOwner") in {"1", "true", "True"}:
        return "10% Owner"
    return "Insider"


def parse_form4_xml(xml_text: str, accession_number: str = "") -> list[dict[str, Any]]:
    """Parse SEC Form 4 XML into flat non-derivative transaction records."""
    root = ET.fromstring(xml_text)
    issuer = root.find("issuer")
    cik = _xml_text(issuer, "issuerCik").zfill(10)
    ticker = _xml_text(issuer, "issuerTradingSymbol").upper()

    owner = root.find("reportingOwner")
    insider_name = _xml_text(owner, "./reportingOwnerId/rptOwnerName")
    role = _resolve_role(owner)

    records: list[dict[str, Any]] = []
    for tx in root.findall("./nonDerivativeTable/nonDerivativeTransaction"):
        tx_date = _xml_text(tx, "./transactionDate/value")
        tx_code = _xml_text(tx, "./transactionCoding/transactionCode").upper()
        shares = _to_float(_xml_text(tx, "./transactionAmounts/transactionShares/value"))
        price = _to_float(_xml_text(tx, "./transactionAmounts/transactionPricePerShare/value"))

        if not tx_date or not tx_code:
            continue

        records.append(
            {
                "accession_number": accession_number,
                "cik": cik,
                "ticker": ticker,
                "insider_name": insider_name,
                "role": role,
                "transaction_date": tx_date,
                "transaction_code": tx_code,
                "shares": shares,
                "price_per_share": price,
                "total_value_usd": round(shares * price, 2),
            }
        )

    return records


def load_ticker_cik_map(user_agent: str = SEC_USER_AGENT) -> dict[str, str]:
    """Fetch official SEC ticker-to-CIK mapping (10-digit zero-padded)."""
    resp = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers={"User-Agent": user_agent},
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()
    return {
        item["ticker"].upper(): str(item["cik_str"]).zfill(10)
        for item in payload.values()
        if item.get("ticker") and item.get("cik_str") is not None
    }


def fetch_recent_form4_transactions(
    cik: str,
    limit: int = 15,
    user_agent: str = SEC_USER_AGENT,
    sleep_seconds: float = 0.15,
) -> list[dict[str, Any]]:
    """Fetch and parse recent Form 4 XML filings for a given 10-digit CIK."""
    padded_cik = str(cik).zfill(10)
    headers = {"User-Agent": user_agent}
    sub_url = f"https://data.sec.gov/submissions/CIK{padded_cik}.json"
    sub_resp = requests.get(sub_url, headers=headers, timeout=20)
    sub_resp.raise_for_status()
    recent = sub_resp.json().get("filings", {}).get("recent", {})

    forms = recent.get("form", [])
    accessions = recent.get("accessionNumber", [])
    primary_docs = recent.get("primaryDocument", [])

    cik_int = str(int(padded_cik))
    results: list[dict[str, Any]] = []
    fetched = 0

    for form, acc, doc in zip(forms, accessions, primary_docs):
        if form != "4" or not doc:
            continue
        # Strip XSLT rendering prefix (e.g., xslF345X05/doc.xml) to fetch raw XML.
        raw_doc = doc.split("/")[-1]
        if not raw_doc.lower().endswith(".xml"):
            continue

        acc_nodash = acc.replace("-", "")
        xml_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{raw_doc}"
        time.sleep(sleep_seconds)
        xml_resp = requests.get(xml_url, headers=headers, timeout=20)
        if xml_resp.status_code != 200:
            continue
        try:
            results.extend(parse_form4_xml(xml_resp.text, accession_number=acc))
        except ET.ParseError:
            continue

        fetched += 1
        if fetched >= limit:
            break

    return results
