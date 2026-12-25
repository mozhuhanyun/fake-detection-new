"""Labeled example claims for offline tests. These include deliberately false statements."""

SAMPLE_DATA = [
    {
        "id": "fake_001",
        "content": "Shocking news! A professor at a leading university has publicly admitted that Earth is flat. An inside source claims the professor revealed at a conference that NASA fabricated all evidence of a spherical Earth. More than 100,000 scientists have reportedly signed a statement of support. Share this to spread the truth!",
        "label": "False",
        "category": "Science rumor"
    },
    {
        "id": "fake_002",
        "content": "Urgent! Share this now! Plain boiled water can cure cancer! A hospital director allegedly confirmed that drinking eight glasses of water above 65 degrees Celsius each day kills cancer cells. Western medical authorities have supposedly concealed this secret to protect chemotherapy profits. Tell everyone you care about!",
        "label": "False",
        "category": "Health rumor"
    },
    {
        "id": "fake_003",
        "content": "Breaking news! A city has announced a three-day suspension of water and electricity beginning tomorrow for maintenance of underground utilities. Residents should stock up on water and food. Source: a screenshot from a local WeChat group.",
        "label": "False",
        "category": "Public services rumor"
    },
    {
        "id": "real_001",
        "content": "Xinhua reported that China's GDP reached 134.9 trillion yuan in 2024, up 5.0% at constant prices from the previous year. Value added amounted to 9.2 trillion yuan in the primary sector, 49.1 trillion in the secondary sector and 76.6 trillion in the tertiary sector.",
        "label": "True",
        "category": "Economic data"
    },
    {
        "id": "real_002",
        "content": "The Ministry of Education announced that the preliminary examinations for 2025 graduate admissions would take place on December 21 and 22, 2024. Subjects include political theory, a foreign language and two specialist papers. Some examinations lasting more than three hours are scheduled for December 23.",
        "label": "True",
        "category": "Education policy"
    },
    {
        "id": "fake_004",
        "content": "Major discovery! Answering a phone while it charges causes an explosion and has already caused 37 deaths! An international safety agency has issued an urgent warning. Tell friends and family immediately never to answer a charging phone. This is a scientifically verified fact!",
        "label": "False",
        "category": "Technology rumor"
    },
    {
        "id": "real_003",
        "content": "The People's Bank of China announced a 0.5 percentage point reduction in the reserve requirement ratio effective September 27, 2024. The weighted average ratio would fall to about 6.6%, releasing approximately one trillion yuan in long-term liquidity.",
        "label": "True",
        "category": "Monetary policy"
    },
    {
        "id": "fake_005",
        "content": "According to a reliable inside source, a major internet company will announce an 80% workforce reduction next week and is close to collapse. Executives have begun transferring assets. All employees should immediately seek new jobs. The information is absolutely true because a friend works there.",
        "label": "False",
        "category": "Business rumor"
    },
    {
        "id": "real_004",
        "content": "According to the National Bureau of Statistics, China's consumer price index rose 0.2% year over year and fell 0.6% month over month in November 2024. Food prices fell 2.7% year over year, while nonfood prices rose 0.7%.",
        "label": "True",
        "category": "Economic data"
    },
    {
        "id": "fake_006",
        "content": "New research proves that playing mobile games for more than two hours a day causes a 30% decline in IQ within a year! A joint Harvard and Oxford study reportedly covered five million people. Parents, confiscate those phones immediately!",
        "label": "False",
        "category": "Education rumor"
    },
    {
        "id": "uncertain_001",
        "content": "An online rumor claims that a city's entire subway system will introduce facial recognition next year, eliminating cards and QR codes. The transport authority said it was reviewing technical options but had not yet set a schedule. Some pilot stations have equipment for security monitoring only.",
        "label": "Uncertain",
        "category": "Technology policy"
    },
    {
        "id": "uncertain_002",
        "content": "Reports suggest that housing prices in a provincial capital fell by more than 15% in three months. The National Bureau of Statistics index for 70 cities indicates a decline of about 5% to 8%. Different sources disagree substantially. Some resale listing prices may have fallen by close to the reported amount.",
        "label": "Uncertain",
        "category": "Economic data"
    },
    {
        "id": "uncertain_003",
        "content": "Social media posts claim that a major company will relocate its headquarters to another city. The company confirmed the opening of a research center there but denied plans to relocate its headquarters. Insiders say that more than 30% of the core team has already moved to the new site.",
        "label": "Uncertain",
        "category": "Business news"
    }
]
