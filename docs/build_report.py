import json
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
root=Path(__file__).resolve().parents[1]
d=json.loads((root/'docs/midpoint_content.json').read_text())
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='ReportTitle',fontName='Helvetica-Bold',fontSize=16,leading=20,textColor=colors.HexColor('#17384f'),spaceAfter=9))
styles.add(ParagraphStyle(name='BulletBody',fontName='Helvetica',fontSize=9.3,leading=11.8,spaceAfter=4,leftIndent=11,firstLineIndent=-8))
styles['Heading2'].textColor=colors.HexColor('#17384f')
styles['Heading2'].spaceBefore=12
story=[Paragraph('PROJECT MIDPOINT CHECK-IN',styles['Normal']),Spacer(1,8),Paragraph(escape(d['title']),styles['ReportTitle']),Paragraph(escape(d['authors']),styles['Normal']),Spacer(1,9)]
for heading,points in d['sections']:
    story.append(KeepTogether([Paragraph(heading,styles['Heading2']),Paragraph('- '+escape(points[0]),styles['BulletBody'])]))
    story.extend(KeepTogether([Paragraph('- '+escape(t),styles['BulletBody'])]) for t in points[1:])
story.append(Paragraph('References',styles['Heading2']))
for r in d['references']: story.append(Paragraph(escape(r),ParagraphStyle(name='Ref',fontSize=7.8,leading=9.5,spaceAfter=3)))
def footer(c,doc):
    c.setFont('Helvetica',8); c.setFillColor(colors.HexColor('#667582'))
    c.drawString(45,27,'Computer Vision | Project Midpoint Check-in')
    c.drawRightString(567,27,str(doc.page))
out=root/'output/midpoint_checkin.pdf'
SimpleDocTemplate(str(out),pagesize=(612,792),rightMargin=45,leftMargin=45,topMargin=40,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer)
print(out)
