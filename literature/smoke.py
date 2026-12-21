"""Offline PDF integration test. No network or user data."""
import io
from unittest.mock import patch
from evidence import pdf, analyze

stream = b"BT /F1 10 Tf 20 700 Td (Figure 1: CMS GNN jet reconstruction assumes constant resolution compared to the baseline model.) Tj ET"
objects = [
    b"<< /Type /Catalog /Pages 2 0 R >>",
    b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
    b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
    b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    b"<< /Length %d >>\nstream\n"%len(stream)+stream+b"\nendstream",
]
data = b"%PDF-1.4\n"
xref = b"xref\n0 6\n0000000000 65535 f \n"
for i,obj in enumerate(objects,1):
    xref += b"%010d 00000 n \n"%len(data)
    data += b"%d 0 obj\n"%i+obj+b"\nendobj\n"
data += xref+b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"%len(data)
with patch("urllib.request.urlopen",return_value=io.BytesIO(data)):
    card = analyze("test","",pdf("2101.10000"))
    assert card["locations"]["assumption"]==[1]
    assert card["groups"]["models"]==["GNN"]
print("PDF integration passed")
