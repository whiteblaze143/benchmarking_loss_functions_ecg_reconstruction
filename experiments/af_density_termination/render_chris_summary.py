"""Render the two-section investigator brief as a fixed two-page PDF."""
from pathlib import Path
import re
import textwrap

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

root=Path(__file__).resolve().parent
text=(root/"reports/CHRIS_MEETING_SUMMARY.md").read_text()
first,*pages=re.split(r"^## Page [12] · ",text,flags=re.M)
assert len(pages)==2
title=first.strip().removeprefix("# ")
with PdfPages(root/"reports/CHRIS_MEETING_SUMMARY.pdf") as pdf:
    for number,page in enumerate(pages,1):
        heading,body=page.split("\n",1)
        fig=plt.figure(figsize=(8.5,11))
        fig.text(.09,.935,title,size=16,weight="bold",color="#142f42")
        fig.text(.09,.893,heading,size=12,weight="bold",color="#142f42")
        y=.85
        for paragraph in re.split(r"\n\s*\n",body.strip()):
            paragraph=re.sub(r"\[([^\]]+)\]\([^)]+\)",r"\1",paragraph)
            paragraph=paragraph.replace("**","")
            is_quote=paragraph.startswith("> ")
            paragraph=" ".join(paragraph.removeprefix("> ").split())
            lines=textwrap.wrap(paragraph,width=77,break_long_words=False)
            for line in lines:
                fig.text(.105 if is_quote else .09,y,line,fontsize=10.1,
                         color="#164767" if is_quote else "#232a30")
                y-=.018
            y-=.015
        assert y>.06, (number,y)
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        assert all(t.get_window_extent(renderer).x1<=.935*fig.bbox.width for t in fig.texts)
        fig.text(.91,.04,str(number),ha="right",size=9,color=".4")
        pdf.savefig(fig)
        plt.close(fig)
