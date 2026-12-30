"""Extract the original embedded figures from the authorized team PDF (PyMuPDF).
Run from repository root: python docs/extract_paper_figures.py
"""
from pathlib import Path
import fitz
ROOT=Path(__file__).resolve().parents[1]
def main():
    doc=fitz.open(ROOT/'docs/paper/team-paper.pdf')
    for physical,caption,name in [(16,'Figure 5:','paper-rules.png'),(27,'Figure 11:','paper-season27.png')]:
        page=doc[physical-1]
        assert caption in page.get_text()
        images=page.get_images(full=True)
        assert len(images)==1, 'Recheck PDF version / figure placement'
        pix=fitz.Pixmap(doc,images[0][0])
        if pix.n>4: pix=fitz.Pixmap(fitz.csRGB,pix)
        pix.save(ROOT/'docs/figures'/name)
        print(f'{name}: physical page {physical}, {pix.width}x{pix.height}')
if __name__=='__main__':main()
