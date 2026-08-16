import os
from pathlib import Path


def create_minimal_pdf_bytes(title: str, paragraphs: list) -> bytes:
    """Generates valid raw PDF 1.4 file bytes using pure Python without third-party dependencies."""
    content_lines = [f"BT /F1 16 Tf 50 750 Td ({title}) Tj ET"]
    y = 720
    for para in paragraphs:
        # Wrap simple paragraph
        words = para.split()
        line = ""
        for word in words:
            if len(line + " " + word) > 75:
                content_lines.append(f"BT /F1 10 Tf 50 {y} Td ({line}) Tj ET")
                y -= 14
                line = word
            else:
                line = (line + " " + word).strip()
        if line:
            content_lines.append(f"BT /F1 10 Tf 50 {y} Td ({line}) Tj ET")
            y -= 20

    stream_content = "\n".join(content_lines)
    stream_len = len(stream_content.encode('utf-8'))

    pdf = (
        "%PDF-1.4\n"
        "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        "4 0 obj << /Length " + str(stream_len) + " >>\nstream\n" + stream_content + "\nendstream\nendobj\n"
        "5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        "xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000244 00000 n \n"
        "trailer << /Size 6 /Root 1 0 R >>\nstartxref\n" + str(300 + stream_len) + "\n%%EOF"
    )
    return pdf.encode('utf-8', errors='ignore')


def create_sample_pdfs(data_dir: Path):
    """Generates sample research grade PDFs for Insurance Policies, Claim Guidelines, and Regulations."""
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Try using reportlab if available
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle('DocTitle', parent=styles['Heading1'], fontSize=16, leading=20)
        body_style = ParagraphStyle('DocBody', parent=styles['BodyText'], fontSize=10, leading=14)

        # 1. insurance_policies.pdf
        p1 = data_dir / "insurance_policies.pdf"
        if not p1.exists():
            doc = SimpleDocTemplate(str(p1), pagesize=letter)
            story = [
                Paragraph("Comprehensive Commercial & Property Insurance Policy Manual", title_style),
                Spacer(1, 10),
                Paragraph("Section 1: Fire & Property Risk Coverage", title_style),
                Paragraph("What is covered under fire insurance: Fire insurance offers financial protection against property damage caused by accidental fire, spontaneous combustion, gas explosion, lightning strikes, and smoke damage. Coverage extends to dwelling structures, industrial plant machinery, office fixtures, and raw material stock inventory. It covers loss directly resulting from firefighting operations including water damage.", body_style),
                Paragraph("Section 2: Premium Calculation Framework", title_style),
                Paragraph("How is premium calculated: Insurance premiums are evaluated using actuarial risk modeling. Key risk factors include total sum insured, occupancy type, property location hazard rating, structural fire resistance standards, claim history, and voluntary deductible selection. Base rates are adjusted for installed safety systems such as automatic fire sprinklers, smoke detectors, and round-the-clock security monitoring.", body_style),
                Paragraph("Section 3: General Policy Exclusions", title_style),
                Paragraph("What are exclusions: Standard policy exclusions specify risks not covered by insurance contracts. Explicit exclusions include war, invasion, act of foreign enemy, nuclear radiation or radioactive contamination, intentional self-inflicted property damage, normal wear and tear, gradual deterioration, illegal operations, and fraudulent claims. Pre-existing damages prior to policy initiation are strictly excluded.", body_style)
            ]
            doc.build(story)

        # 2. claim_guidelines.pdf
        p2 = data_dir / "claim_guidelines.pdf"
        if not p2.exists():
            doc = SimpleDocTemplate(str(p2), pagesize=letter)
            story = [
                Paragraph("Standard Operating Procedure for Insurance Claim Settlement", title_style),
                Spacer(1, 10),
                Paragraph("Clause 4.1: Claim Documentation Standards", title_style),
                Paragraph("What documents are required for claim settlement: To process a property or risk claim, policyholders must submit: (1) Fully completed and signed claim form, (2) Original insurance policy certificate, (3) Police First Information Report (FIR) for theft or malicious damage, (4) Itemized repair estimates and bills, (5) Proof of loss including photographs and videos, (6) Medical bills in bodily injury cases, and (7) Official surveyor loss assessment reports.", body_style),
                Paragraph("Clause 4.2: Flood & Natural Calamity Damage Evaluation", title_style),
                Paragraph("How is flood damage evaluated: Flood damage assessment requires immediate notification within 24 hours. Certified independent loss surveyors measure water inundation crest levels, evaluate structural foundation integrity, test electrical/mechanical equipment submergence damage, apply itemized depreciation rates based on asset age, and calculate net claim payable after deducting agreed policy deductibles and salvage value.", body_style)
            ]
            doc.build(story)

        # 3. regulations.pdf
        p3 = data_dir / "regulations.pdf"
        if not p3.exists():
            doc = SimpleDocTemplate(str(p3), pagesize=letter)
            story = [
                Paragraph("Regulatory Directives for Risk Assessment & Underwriting Compliance", title_style),
                Spacer(1, 10),
                Paragraph("Article 12: Statutory Disclosure & Underwriting Standards", title_style),
                Paragraph("Underwriters must adhere strictly to statutory solvency margins and risk exposure limits. Policy exclusions must be prominently disclosed to policyholders prior to policy issuance. All premium calculations must be transparently documented and subject to annual regulatory audits.", body_style)
            ]
            doc.build(story)

    except ImportError:
        # Dependency-free Pure Python PDF Generator Fallback
        p1 = data_dir / "insurance_policies.pdf"
        if not p1.exists():
            pdf_b = create_minimal_pdf_bytes(
                "Comprehensive Insurance Policy Manual",
                [
                    "What is covered under fire insurance: Fire insurance offers financial protection against property damage caused by accidental fire, spontaneous combustion, gas explosion, lightning strikes, and smoke damage. Coverage extends to dwelling structures, industrial plant machinery, office fixtures, and raw material stock inventory.",
                    "How is premium calculated: Insurance premiums are evaluated using actuarial risk modeling. Key risk factors include total sum insured, occupancy type, property location hazard rating, structural fire resistance standards, claim history, and voluntary deductible selection.",
                    "What are exclusions: Standard policy exclusions specify risks not covered by insurance contracts. Explicit exclusions include war, invasion, act of foreign enemy, nuclear radiation or radioactive contamination, intentional self-inflicted property damage, normal wear and tear, gradual deterioration, illegal operations, and fraudulent claims."
                ]
            )
            with open(p1, "wb") as f:
                f.write(pdf_b)

        p2 = data_dir / "claim_guidelines.pdf"
        if not p2.exists():
            pdf_b = create_minimal_pdf_bytes(
                "Standard Claim Settlement Guidelines",
                [
                    "What documents are required for claim settlement: To process a property or risk claim, policyholders must submit: (1) Fully completed and signed claim form, (2) Original insurance policy certificate, (3) Police First Information Report (FIR), (4) Itemized repair estimates and bills, (5) Proof of loss including photographs, and (6) Official surveyor loss assessment reports.",
                    "How is flood damage evaluated: Flood damage assessment requires immediate notification within 24 hours. Certified independent loss surveyors measure water inundation crest levels, evaluate structural foundation integrity, test equipment submergence damage, apply itemized depreciation rates based on asset age, and calculate net claim payable after deducting agreed policy deductibles."
                ]
            )
            with open(p2, "wb") as f:
                f.write(pdf_b)

        p3 = data_dir / "regulations.pdf"
        if not p3.exists():
            pdf_b = create_minimal_pdf_bytes(
                "Regulatory Directives & Risk Solvency",
                [
                    "Underwriters must adhere strictly to statutory solvency margins and risk exposure limits. Policy exclusions must be prominently disclosed to policyholders prior to policy issuance. All premium calculations must be transparently documented and subject to annual regulatory audits."
                ]
            )
            with open(p3, "wb") as f:
                f.write(pdf_b)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config import DATA_DIR
    create_sample_pdfs(DATA_DIR)
    print("Sample insurance PDFs successfully created!")
