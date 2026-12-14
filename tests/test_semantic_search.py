
from src.paper_search import semantic_search

questions = [
    "How is deep learning used to detect brain tumors in MRI images?",
    "What techniques are used for brain tumor segmentation?",
    "What are the advantages of CNNs in medical image analysis?",
    "How is the U-Net architecture used in medical imaging?",
    "What challenges exist in automated brain tumor detection?"
]

for i, question in enumerate(questions):

    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    results = semantic_search(
        question,
        top_k=5,
        force_rebuild=(i == 0)
    )

    for number, result in enumerate(results, start=1):
        print(f"\nResult {number}")
        print("Paper:", result["title"])
        print("Page:", result["page_number"])
        print("Similarity:", round(result["score"], 4))
        print("Passage:", result["text"][:350])
