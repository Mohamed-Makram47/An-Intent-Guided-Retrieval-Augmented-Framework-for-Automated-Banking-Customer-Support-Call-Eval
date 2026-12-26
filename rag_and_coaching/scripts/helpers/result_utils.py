"""
Helpers for formatting and saving call results.
"""
import csv
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

DIVIDER = "=" * 70


def out_of_five(score: float) -> int:
    """0-100 score as 1-5, the scale of the human ratings (halves are rounded up)."""
    return max(1, int(score / 20 + 0.5))


def save_scores_csv(results: list, path: Path) -> None:
    """One line per call: its name and its scores, nothing else. Opens in Excel."""
    rows = [["Call", "Compliance (50)", "Resolution (30)", "Communication (20)", "Final (100)", "Overall (5)"]]
    for r in results:
        s = r.get("score")
        if s is None:
            rows.append([r["call_id"], "not scored"])
            continue
        final         = s["final_score"]
        resolution    = round(0.3 * s["issue_resolution"]["score"], 1)
        communication = round(0.2 * s["communication"]["score"], 1)
        # Taken from the final score, so that the three parts always add up to it
        compliance    = round(final - resolution - communication, 1)
        rows.append([r["call_id"], compliance, resolution, communication, final, round(final / 20, 2)])
    _write_csv(rows, path)


def save_judge_reasons_excel(results: list, path: Path) -> None:
    """One line per call: a green or red verdict, the resolution reason and the communication note."""
    rows = [["Call", "Verdict", "Resolution reason", "Communication note"]]
    for r in results:
        s = r.get("score") or {}
        rows.append([r["call_id"], r["verdict"],
                     s.get("issue_resolution", {}).get("reason", "not scored"),
                     s.get("communication", {}).get("note", "not scored")])
    _write_xlsx(rows, path, widths=(48, 12, 75, 75), styles={"ok": 2, "violation": 3})


def _write_xlsx(rows: list, path: Path, widths: tuple, styles: dict) -> None:
    """Small Excel writer (no extra library). Cell styles: 0 normal, 1 header, 2 green, 3 red."""
    ns, office = "http://schemas.openxmlformats.org/spreadsheetml/2006/main", "http://schemas.openxmlformats.org"
    head  = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    fill  = '<fill><patternFill patternType="solid"><fgColor rgb="{}"/></patternFill></fill>'.format
    font  = '<font>{}<sz val="11"/><color rgb="{}"/><name val="Calibri"/></font>'.format
    xf    = ('<xf numFmtId="0" fontId="{0}" fillId="{1}" borderId="0" xfId="0" applyFont="1" applyFill="1" '
             'applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>').format
    lines = []
    for y, row in enumerate(rows, 1):
        cells = "".join(
            f'<c r="{chr(65 + x)}{y}" s="{1 if y == 1 else styles.get(v, 0)}" t="inlineStr">'
            f'<is><t xml:space="preserve">{escape(str(v))}</t></is></c>' for x, v in enumerate(row))
        lines.append(f'<row r="{y}">{cells}</row>')
    columns = "".join(f'<col min="{n}" max="{n}" width="{w}" customWidth="1"/>' for n, w in enumerate(widths, 1))
    files = {
        "[Content_Types].xml":
            f'<Types xmlns="{office}/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>' + "".join(
                f'<Override PartName="/xl/{part}.xml" ContentType="application/vnd.openxmlformats-officedocument.'
                f'spreadsheetml.{kind}+xml"/>' for part, kind in
                (("workbook", "sheet.main"), ("worksheets/sheet1", "worksheet"), ("styles", "styles"))) + '</Types>',
        "_rels/.rels":
            f'<Relationships xmlns="{office}/package/2006/relationships"><Relationship Id="rId1" '
            f'Type="{office}/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        "xl/workbook.xml":
            f'<workbook xmlns="{ns}" xmlns:r="{office}/officeDocument/2006/relationships"><sheets>'
            '<sheet name="Judge reasons" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels":
            f'<Relationships xmlns="{office}/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{office}/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet1.xml"/><Relationship Id="rId2" '
            f'Type="{office}/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>',
        "xl/styles.xml":
            f'<styleSheet xmlns="{ns}"><fonts count="4">{font("", "FF000000")}{font("<b/>", "FF000000")}'
            f'{font("<b/>", "FF006100")}{font("<b/>", "FF9C0006")}</fonts>'
            '<fills count="4"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/>'
            f'</fill>{fill("FFC6EFCE")}{fill("FFFFC7CE")}</fills>'
            '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            f'<cellXfs count="4">{xf(0, 0)}{xf(1, 0)}{xf(2, 2)}{xf(3, 3)}</cellXfs></styleSheet>',
        "xl/worksheets/sheet1.xml":
            f'<worksheet xmlns="{ns}"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" '
            'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
            f'<cols>{columns}</cols><sheetData>{"".join(lines)}</sheetData>'
            f'<autoFilter ref="A1:{chr(64 + len(widths))}{len(rows)}"/></worksheet>',
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, head + text)


def _write_csv(rows: list, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # -sig: Excel then reads symbols like a pound sign
        csv.writer(f).writerows(rows)


def print_summary(total: int, violations: int) -> None:
    """
    Prints a high-level experiment metrics summary.

    Args:
        total (int): Total number of transcripts evaluated.
        violations (int): Number of calls with violations.
    """
    print(DIVIDER)
    print(f"  Transcripts evaluated : {total}")
    print(f"  Calls with violations : {violations}")
    if total > 0:
        comp_rate = ((total - violations) / total) * 100
    else:
        comp_rate = 0.0
    print(f"  Compliance rate       : {comp_rate:.1f}%")
    print(DIVIDER)


def save_results(all_results: list, results_path) -> None:
    """
    Saves experiment results as JSON to the given path.

    Args:
        all_results (list): List of result dicts to save.
        results_path: Path object or string for the output file.
    """
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nResults saved to: {results_path.resolve()}")


def build_result(call_id, predicted_label, result) -> dict:
    """
    Builds a standard result dict from a call evaluation.

    Args:
        call_id: The call identifier string.
        predicted_label: The predicted fine intent label.
        result: The evaluation result dict from an evaluator.

    Returns:
        dict: Standardised result dictionary.
    """
    return {
        "call_id":              call_id,
        "fine_label_predicted": predicted_label,
        "verdict":              result.get("verdict"),
        "recovered":            result.get("recovered"),
        "recovery_note":        result.get("recovery_note"),
        "violations":           result.get("violations"),
        "overall_summary":      result.get("overall_summary"),
    }
