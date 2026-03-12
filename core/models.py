from pydantic import BaseModel



class ProcessedDocument(BaseModel):
    filename: str
    total_pages: int
    total_chunks: int
    summary: str


