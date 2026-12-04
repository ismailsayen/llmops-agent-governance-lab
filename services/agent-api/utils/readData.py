from pathlib import Path
import pandas as pd
from docx import Document

DATA_DIR = Path(__file__).parent.parent / "data"

print(DATA_DIR)

if not DATA_DIR.exists():
    print(f"Warning: Data directory {DATA_DIR} does not exist. Please ensure the data files are present.")

def load_tickets()-> dict[str, dict[str, any]]:
    frames: list[pd.DataFrame] = []
    for child in DATA_DIR.iterdir():
        if child.is_file() and child.name.startswith("tickets") and child.suffix == ".csv":
            path = DATA_DIR / child.name
            if path.exists():
                frame = pd.read_csv(path)
                frames.append(frame)
    if not frames:
        return {}
    df = pd.concat(frames, ignore_index=True)
    df["ticket_id_norm"] = df["ticket_id"].astype(str).str.strip().str.upper()

    return {
        row["ticket_id_norm"]: {
            "id": row["ticket_id"],
            "system_id": row["system_id"],
            "type": row["type"],
            "opened": row["opened"],
            "priority": row["priority"],
            "status": row["status"],
            "hours_to_close": int(row["hours_to_close"]),
        }
        for _, row in df.iterrows()
    }
    
TICKETS_DB: dict[str, dict[str, any]] = load_tickets()
    
def get_ticket(message: str) -> dict[str, any]:
    ticket_id = message.strip().upper()
    return TICKETS_DB.get(ticket_id, None)


def load_faq()->list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    if not DATA_DIR.exists():
        return docs
    for child in DATA_DIR.iterdir():
        if child.is_file() and child.name.lower().startswith("faq") and child.suffix == ".docx":
            document = Document(child)
            for table in document.tables:
                for row in table.rows[1:]:  
                    cells = [cell.text.strip() for cell in row.cells]
                    if len(cells) >= 4 and cells[0]:
                        docs.append(
                            {
                                "id": cells[0],
                                "topic": cells[1],
                                "keywords": cells[2],
                                "answer": cells[3],
                                "source_file": child.name,
                            }
                        )
    return docs

def get_faq_by_id(faq_id: str) -> dict[str, str] | None:
    faq_id_norm = faq_id.strip().upper()
    for faq in load_faq():
        if faq["id"].strip().upper() == faq_id_norm:
            return faq
    return None

