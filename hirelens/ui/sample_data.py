"""Fictional demonstration inputs for the Streamlit app and the demo script.

All people, employers and contact details are invented. The resumes include contact
lines and personal fields on purpose, to show that they are removed before analysis.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SamplePair:
    key: str
    title: str
    description: str
    resume: str
    job: str


_CLINIC_JD = """Clinic Operations Manager

About the role
Greenfield Family Clinic is a busy outpatient clinic serving about 300 patients a week. You will keep daily operations running smoothly for patients and staff.

Responsibilities
- Coordinate daily outpatient clinic workflows and staff rosters
- Oversee patient scheduling and intake
- Maintain medical records and ensure compliance with privacy regulations
- Supervise front-desk and administrative staff

Requirements
- 3+ years of experience in clinic or healthcare administration
- Experience with patient scheduling and intake
- Knowledge of medical records management and compliance
- Experience supervising administrative staff
- Strong written and verbal communication
- Must be able to work on-site at the clinic

Nice to have
- Experience with medical billing software
- Experience reducing patient wait times
"""

_CLINIC_RESUME = """Alex Morgan
alex.morgan@example.com | +1 555 010 2233
Gender: Male | Age: 38

PROFESSIONAL SUMMARY
Healthcare administrator with six years of experience improving outpatient clinic operations.

EXPERIENCE
Clinic Coordinator | City Care Clinic | Jan 2021 - Present
- Coordinated daily outpatient workflows and staff rosters for a team of 14.
- Scheduled 45 patient appointments daily while cutting wait times by 20%.
- Audited 500 medical records each quarter with 99% compliance accuracy.
- Supervised four front-desk coordinators and trained new administrative staff.
- Reduced billing backlog by 35% through standardised intake checklists.

Patient Services Assistant | Riverside Medical Centre | Mar 2018 - Dec 2020
- Managed patient intake and appointment scheduling for two physicians.
- Maintained electronic patient records and handled records requests.

EDUCATION
B.Sc. in Health Administration, State University, 2017

SKILLS
Patient scheduling, Medical records, Billing software, Team supervision, Communication
"""

_FINANCE_JD = """Financial Controller

Responsibilities
- Prepare monthly management accounts and board reports
- Lead the annual budgeting and forecasting process
- Oversee a team of three accountants

Requirements
- 8+ years of accounting experience, including 2 years in a managerial role
- Chartered accountant qualification is mandatory
- Advanced Excel and ERP experience
- Knowledge of IFRS reporting

Nice to have
- Experience with multi-entity consolidation
"""

_FINANCE_RESUME = """Jordan Lee
jordan.lee@example.org | +44 20 7946 0000

WORK HISTORY
Acme Textiles Ltd
Accounts Payable Lead
March 2018 to August 2022
Managed vendor payments of about $2M annually and reconciled ledgers monthly.
Introduced a three-way matching process that cut invoice disputes by 30%.

Bright Future School
Finance Officer
Aug 2012 - Jun 2017
Prepared the annual budget and monthly reports for the school board.

EDUCATION
MBA, Finance - Northern Business School (2011)
B.Com, Delhi University, 2009

Skills: budgeting, forecasting, SAP, Excel
"""

_MARKETING_JD = """Marketing Manager

Responsibilities
- Plan and run multi-channel marketing campaigns
- Manage the marketing budget and report on campaign results
- Lead the content calendar

Requirements
- 3+ years of marketing experience
- Experience running paid social and email campaigns
- Strong analytical skills, including campaign reporting
- Excellent written communication

Nice to have
- Experience with marketing automation tools
"""

_MARKETING_STUFFED_RESUME = """Sam Rivera
sam.rivera@example.net

SUMMARY
Marketing, campaigns, paid social, email marketing, SEO, content marketing, analytics, reporting,
marketing automation, branding, social media, growth hacking, marketing strategy

SKILLS
Paid social, Paid social, Paid social, Email marketing, Email marketing, Email marketing,
Campaign reporting, Campaign reporting, Campaign reporting, SEO, SEO, SEO, Content marketing,
Marketing automation, Marketing automation, Analytics, Analytics, Branding, Branding, Social media,
Social media, Growth hacking, Growth hacking, Marketing strategy, Marketing strategy, Copywriting,
Copywriting, Lead generation, Lead generation, CRM, CRM, A/B testing, A/B testing, Market research

EXPERIENCE
Office Assistant | Harbour Supplies | 2022 - 2023
- Filed invoices and answered customer phone calls.
"""

_ANALYST_JD = """Reporting Analyst

About the role
The finance operations team at Northwind Logistics needs an analyst who turns raw data into clear reports for managers.

Responsibilities
- Create reports, dashboards and data visualizations for department heads
- Communicate insights and recommendations to stakeholders
- Maintain the accuracy of source data used in reporting

Requirements
- 2+ years of experience in reporting or data analysis
- Experience building dashboards and data visualizations
- Ability to communicate findings to non-technical stakeholders
- Experience checking and cleaning data for accuracy
- Proficiency with spreadsheets and a business intelligence tool

Nice to have
- Experience automating recurring reports
"""

_ANALYST_RESUME = """Casey Brooks
casey.brooks@example.com | +1 555 010 7788
Date of birth: 14 March 1994

SUMMARY
Data analyst who turns operational data into decisions for managers.

EXPERIENCE
Business Analyst | Harbor Retail Group | Feb 2021 - Present
- Developed Power BI dashboards to visualize organizational data and present actionable insights to regional managers.
- Presented monthly findings to department heads and recommended changes that cut stock write-offs by 12%.
- Validated and corrected source data before each reporting cycle, reducing reporting errors by 40%.
- Scheduled refreshes so weekly sales reports are produced without manual work.

Junior Analyst | Bluebird Insurance | Jul 2019 - Jan 2021
- Compiled weekly claims statistics in Excel for the operations team.

EDUCATION
B.Sc. in Statistics, Northern University, 2019

SKILLS
Excel, Power BI, SQL
"""

SAMPLES: tuple[SamplePair, ...] = (
    SamplePair(
        key="clinic",
        title="Healthcare administration: well-evidenced resume",
        description="A strong, measurable match. Shows demonstrated evidence and redaction of personal details.",
        resume=_CLINIC_RESUME,
        job=_CLINIC_JD,
    ),
    SamplePair(
        key="finance",
        title="Finance: partial match with a mandatory credential",
        description="Experience is relevant but a mandatory qualification is not documented.",
        resume=_FINANCE_RESUME,
        job=_FINANCE_JD,
    ),
    SamplePair(
        key="marketing",
        title="Marketing: keyword-stuffed resume",
        description="Skills are repeated in lists with no described work. Stuffing safeguards limit the credit.",
        resume=_MARKETING_STUFFED_RESUME,
        job=_MARKETING_JD,
    ),
    SamplePair(
        key="analyst",
        title="Reporting: equivalent wording",
        description="The resume describes the same work in different words from the job description.",
        resume=_ANALYST_RESUME,
        job=_ANALYST_JD,
    ),
)

SAMPLES_BY_KEY: dict[str, SamplePair] = {s.key: s for s in SAMPLES}