
import re
from collections import Counter
from itertools import combinations


# ============================================================
# 1. DOMAIN ENTITY DICTIONARY
# ============================================================

ENTITY_PATTERNS = {
    "DISEASE": [
        r"\bbrain tumors?\b",
        r"\bbrain tumours?\b",
        r"\bbreast cancer\b",
        r"\bcovid-19\b",
        r"\bosteoporosis\b",
        r"\bpancreatitis\b",
        r"\bpneumonia\b",
        r"\bglioma\b",
        r"\bcancer\b"
    ],

    "MODEL": [
        r"\bVGG16\b",
        r"\bResNet(?:50|101)?\b",
        r"\bU-Net\b",
        r"\bCNNs?\b",
        r"\bR-CNN\b",
        r"\bYOLO(?:v\d+)?\b",
        r"\bBERT\b",
        r"\bLSTM\b",
        r"\bRandom Forest\b",
        r"\bXGBoost\b"
    ],

    "METHOD": [
        r"\bdeep learning\b",
        r"\bmachine learning\b",
        r"\bimage segmentation\b",
        r"\bsemantic segmentation\b",
        r"\btransfer learning\b",
        r"\bdata augmentation\b",
        r"\bfeature extraction\b",
        r"\bclassification\b",
        r"\bobject detection\b"
    ],

    "DATASET": [
        r"\bImageNet\b",
        r"\bMNIST\b",
        r"\bCIFAR-10\b",
        r"\bCIFAR-100\b",
        r"\bBraTS\b",
        r"\bISIC\b",
        r"\bChestX-ray14\b"
    ],

    "METRIC": [
        r"\baccuracy\b",
        r"\bprecision\b",
        r"\brecall\b",
        r"\bF1[- ]score\b",
        r"\bAUC\b",
        r"\bROC\b",
        r"\bDice coefficient\b",
        r"\bIoU\b",
        r"\bmIoU\b",
        r"\bsensitivity\b",
        r"\bspecificity\b"
    ]
}


# ============================================================
# 2. TEXT UTILITIES
# ============================================================

def clean_entity(value):
    return re.sub(
        r"\s+",
        " ",
        value.strip(" \t\n.,;:()[]{}")
    )


def split_sentences(text):
    return [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+|\n+",
            text or ""
        )
        if sentence.strip()
    ]


# ============================================================
# 3. NAMED ENTITY EXTRACTION
# ============================================================

def extract_entities(text):
    """
    Extract domain-specific entities using regular expressions.

    Entity positions are retained for evidence traceability.
    """

    if not isinstance(text, str):
        return []

    entities = []

    for entity_type, patterns in ENTITY_PATTERNS.items():

        for pattern in patterns:

            for match in re.finditer(
                pattern,
                text,
                flags=re.IGNORECASE
            ):

                value = clean_entity(match.group())

                entities.append({
                    "text": value,
                    "type": entity_type,
                    "start": match.start(),
                    "end": match.end()
                })

    # Remove overlapping duplicate matches.
    entities.sort(
        key=lambda item: (
            item["start"],
            -(item["end"] - item["start"])
        )
    )

    unique_entities = []
    occupied = []

    for entity in entities:

        duplicate = any(
            entity["start"] < end
            and entity["end"] > start
            and entity["type"] == entity_type
            for start, end, entity_type in occupied
        )

        if not duplicate:

            unique_entities.append(entity)

            occupied.append((
                entity["start"],
                entity["end"],
                entity["type"]
            ))

    return unique_entities


# ============================================================
# 4. RELATIONSHIP EXTRACTION
# ============================================================

def extract_relationships(text):
    """
    Extract candidate relationships from sentence-level evidence.

    Relations are accepted only when the expected entity types
    occur in the same sentence as the relationship trigger.
    """

    if not isinstance(text, str):
        return []

    relationships = []

    relation_rules = [
        {
            "relation": "USES_MODEL",
            "trigger": (
                r"\b(?:uses?|used|utilizes?|utilised|"
                r"employs?|employed|based on)\b"
            ),
            "entity_types": ["MODEL"]
        },
        {
            "relation": "EVALUATED_BY",
            "trigger": (
                r"\b(?:evaluated|measured|assessed|"
                r"validated)\s+(?:using|by|with)\b"
            ),
            "entity_types": ["METRIC"]
        },
        {
            "relation": "APPLIED_TO",
            "trigger": (
                r"\b(?:applied|designed|developed|"
                r"used)\s+for\b"
            ),
            "entity_types": ["DISEASE", "DATASET"]
        }
    ]

    for sentence in split_sentences(text):

        sentence_entities = extract_entities(sentence)

        for rule in relation_rules:

            trigger_match = re.search(
                rule["trigger"],
                sentence,
                flags=re.IGNORECASE
            )

            if not trigger_match:
                continue

            matching_entities = [
                entity
                for entity in sentence_entities
                if entity["type"] in rule["entity_types"]
            ]

            for entity in matching_entities:

                relationships.append({
                    "relation": rule["relation"],
                    "entity": entity["text"],
                    "entity_type": entity["type"],
                    "evidence_sentence": sentence,
                    "confidence": "rule_based_candidate"
                })

    return relationships


# ============================================================
# 5. ENTITY CO-OCCURRENCE
# ============================================================

def get_entity_cooccurrence(text):
    """
    Identify entities appearing in the same sentence.

    Co-occurrence does not establish a semantic or causal relation.
    """

    results = []

    for sentence in split_sentences(text):

        entities = extract_entities(sentence)

        for first, second in combinations(entities, 2):

            results.append({
                "entity_1": first["text"],
                "entity_1_type": first["type"],
                "entity_2": second["text"],
                "entity_2_type": second["type"],
                "evidence_sentence": sentence
            })

    return results


# ============================================================
# 6. SINGLE DOCUMENT ANALYSIS
# ============================================================

def analyse_document(text):

    entities = extract_entities(text)

    relationships = extract_relationships(text)

    cooccurrences = get_entity_cooccurrence(text)

    entity_counts = Counter(
        entity["type"]
        for entity in entities
    )

    return {
        "entities": entities,
        "relationships": relationships,
        "cooccurrences": cooccurrences,
        "entity_summary": dict(entity_counts),
        "total_entities": len(entities),
        "total_relationships": len(relationships),
        "total_cooccurrences": len(cooccurrences)
    }


# ============================================================
# 7. MULTI-DOCUMENT ANALYSIS
# ============================================================

def analyse_multiple_documents(documents):

    results = []

    for document in documents:

        text = document.get("text", "")

        analysis = analyse_document(text)

        results.append({
            "document_id": document.get("document_id"),
            "title": document.get("title"),
            "analysis": analysis
        })

    return results


# ============================================================
# 8. COMMAND-LINE TEST
# ============================================================

if __name__ == "__main__":

    sample_text = """
    Brain tumor detection is an important medical AI task.

    The proposed system uses CNN and VGG16 models.

    The model performs image segmentation.

    Its performance is evaluated using accuracy and Dice coefficient.
    """

    result = analyse_document(sample_text)

    print("\nENTITY EXTRACTION")
    print("=================")

    for entity in result["entities"]:
        print(entity)

    print("\nRELATIONSHIP EXTRACTION")
    print("=======================")

    for relationship in result["relationships"]:
        print(relationship)

    print("\nENTITY SUMMARY")
    print("==============")

    print(result["entity_summary"])

    print("\nTOTALS")
    print("======")

    print("Entities:", result["total_entities"])
    print("Relationships:", result["total_relationships"])
    print("Co-occurrences:", result["total_cooccurrences"])
