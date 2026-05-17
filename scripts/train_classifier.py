"""
scripts/train_classifier.py
────────────────────────────
Train the document classifier on the BBC News dataset.

WHY BBC News?
  - Freely available via Hugging Face datasets
  - 2,225 articles across 5 categories (politics, sport, business, entertainment, tech)
  - Clean, well-labelled, representative of real document classification tasks

We supplement it with synthetic examples for categories not in BBC News
(resume, legal_document, financial_report, email).

RUN THIS FIRST before starting the API:
  python scripts/train_classifier.py

After running, the trained model is saved to data/models/classifier.pkl
"""

import sys
import logging
from pathlib import Path

# Add project root to path so we can import our modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.classifier import DocumentClassifier
from config.settings import settings

logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_bbc_dataset() -> tuple[list[str], list[str]]:
    """Load BBC News articles from Hugging Face datasets."""
    try:
        from datasets import load_dataset
        logger.info("Downloading BBC News dataset from Hugging Face...")
        ds = load_dataset("SetFit/bbc-news", split="train")

        # Map BBC categories to our category scheme
        label_map = {
            "politics": "news_article",
            "sport": "news_article",
            "business": "financial_report",
            "entertainment": "blog_post",
            "tech": "news_article",
        }

        texts, labels = [], []
        for item in ds:
            category = label_map.get(item["label_text"], "news_article")
            texts.append(item["text"])
            labels.append(category)

        logger.info(f"Loaded {len(texts)} BBC News articles")
        return texts, labels
    except Exception as e:
        logger.warning(f"Could not load BBC dataset: {e}")
        return [], []


def get_synthetic_examples() -> tuple[list[str], list[str]]:
    """
    Return a small set of hand-written examples for categories not covered
    by the BBC dataset. In a real project you'd use a proper labelled dataset.
    """
    examples = {
        "resume": [
            "Jane Doe | Software Engineer | jane@email.com\nEducation: BSc Computer Science, University of Berlin, 2020.\nExperience: Backend Developer at TechCorp (2020-2023). Built REST APIs with Python and FastAPI. Reduced API response time by 40%.\nSkills: Python, FastAPI, PostgreSQL, Docker, React.",
            "Max Müller | Data Scientist\nMSc Data Science, TU Munich, 2021\nExperience: ML Engineer at Analytics GmbH. Built recommendation system using collaborative filtering. Published research on NLP.\nSkills: Python, scikit-learn, PyTorch, SQL, Spark",
            "Anna Schmidt | Product Manager | 5 years experience\nEducation: MBA, ESADE Business School\nExperience: Led product roadmap for SaaS platform with 50k users. Increased retention by 25% through A/B testing.\nSkills: Jira, SQL, Figma, Agile, OKRs",
        ],
        "legal_document": [
            "SERVICE AGREEMENT\nThis Agreement is entered into as of January 1, 2024, between Acme Corporation ('Client') and TechServices GmbH ('Provider'). WHEREAS, Provider desires to provide software development services; NOW, THEREFORE, in consideration of the mutual covenants herein, the parties agree: 1. Services. Provider shall deliver software according to Exhibit A. 2. Payment. Client shall pay €10,000 monthly within 30 days of invoice.",
            "PRIVACY POLICY\nEffective Date: March 1, 2024. This Privacy Policy describes how DataCo ('we', 'us', 'our') collects, uses, and shares personal information. GDPR Compliance: We process personal data lawfully under Article 6 of the GDPR. Data Retention: We retain personal data for no longer than 2 years. Rights: You have the right to access, rectify, and erase your personal data.",
            "COURT ORDER\nIN THE REGIONAL COURT OF BERLIN. Case No. 12 O 345/24. The defendant is ordered to pay damages of €50,000 to the plaintiff within 14 days of this judgment. Costs of the proceedings shall be borne by the defendant. This judgment is immediately enforceable upon posting of a bond.",
        ],
        "email": [
            "From: alice@company.com\nTo: team@company.com\nSubject: Q3 Planning Meeting\n\nHi team,\n\nI wanted to follow up on last week's discussion. Can we schedule a meeting this Thursday at 2pm to discuss Q3 targets? Please let me know if the time works. I'll send a calendar invite once we confirm.\n\nBest,\nAlice",
            "From: noreply@shop.com\nTo: customer@email.com\nSubject: Your order has shipped!\n\nDear Customer,\n\nGreat news! Your order #12345 has been shipped and is on its way.\nTracking number: DE123456789\nEstimated delivery: 3-5 business days\n\nThank you for shopping with us!",
        ],
        "scientific_paper": [
            "Abstract: This study investigates the effect of transformer architectures on zero-shot document classification. We propose a novel approach using contrastive learning that achieves state-of-the-art results on the AG News benchmark (F1: 0.94). Methods: We fine-tuned a BERT-base model on 10,000 labelled examples using a learning rate of 2e-5 and batch size of 32. Results show a 4.2% improvement over the baseline SVM approach. Conclusion: Large language model representations significantly improve classification accuracy.",
            "Introduction: Machine learning has transformed natural language processing. Recent advances in self-supervised learning (Devlin et al., 2019; Brown et al., 2020) have enabled models to generalise across tasks with minimal labelled data. In this paper, we evaluate four pre-trained models on the task of document classification. Our contributions are: (1) a comparative benchmark, (2) a new evaluation methodology, (3) open-source code and datasets.",
        ],
    }

    texts, labels = [], []
    for label, docs in examples.items():
        for doc in docs:
            texts.append(doc)
            labels.append(label)

    return texts, labels


def main():
    logger.info("=" * 50)
    logger.info("SmartDoc Classifier Training")
    logger.info("=" * 50)

    # Collect training data
    bbc_texts, bbc_labels = load_bbc_dataset()
    syn_texts, syn_labels = get_synthetic_examples()

    all_texts = bbc_texts + syn_texts
    all_labels = bbc_labels + syn_labels

    if len(all_texts) < 10:
        logger.error("Not enough training data. Check your internet connection for the BBC dataset.")
        sys.exit(1)

    logger.info(f"Total training examples: {len(all_texts)}")
    logger.info(f"Category distribution:")
    from collections import Counter
    for cat, count in Counter(all_labels).most_common():
        logger.info(f"  {cat}: {count}")

    # Train
    clf = DocumentClassifier()
    metrics = clf.train(all_texts, all_labels)
    logger.info(f"Training accuracy: {metrics['train_accuracy']:.3f}")
    logger.warning("Note: This is training accuracy. Always evaluate on a held-out test set in production!")

    # Save
    clf.save()
    logger.info("✅ Model saved. You can now start the API.")


if __name__ == "__main__":
    main()
