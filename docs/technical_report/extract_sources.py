"""Extract searchable page text from the report's local source PDFs."""

from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "source_text"
SOURCES = {
    "crossstacks": ROOT / "docs/research/crossstacks/CROSSStacks_A_Dataset_and_a_Simulative_Study_of_Storage_Allocation_Strategies_for_Cross-Docking_Block-Stacking_Warehouses.pdf",
    "casim_paper": ROOT / "docs/research/casim_paper/wsc26_triggers_and_conditions_publication-5.pdf",
    "casop": ROOT / "docs/research/casop/CASOP_Paper.pdf",
    "stochastic_waiting_notes": ROOT / "docs/research/stochastic_waiting/Stochastic_Dynamic_Routing_Heuristic.pdf",
    "walk_or_wait": ROOT / "docs/research/walk_or_wait/Walk_or_Wait_orig_with_els_tex.pdf",
}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, source in SOURCES.items():
        reader = PdfReader(source)
        pages = [f"# Page {number}\n\n{(page.extract_text() or '').replace(chr(0), '')}"
                 for number, page in enumerate(reader.pages, start=1)]
        (OUT / f"{name}.md").write_text("\n\n---\n\n".join(pages), encoding="utf-8")
        print(f"{name}: {len(pages)} pages")


if __name__ == "__main__":
    main()
