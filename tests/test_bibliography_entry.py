"""Night run (50 arXiv papers): reference-list entries reached QA generation
("What journal published ...?"). is_bibliography_entry closes the gap in
every filter tier without dropping body sentences that cite a paper."""
import pytest

from rag_gt.facts.domain_filter import is_bibliography_entry

ENTRIES = [
    'K. Zhou, B. Sisman, R. Liu, and H. Li, "Emotional voice conversion: Theory, databases and esd," '
    "Speech Communication, vol. 137, 2022.",
    "Savci, “Analysis of the decay in QCD,” Phys. Rev. D 81, 056006 (2010), [arXiv:1001.0227 [hep-ph]].",
    '[5] J. Ma, Y. He, F. Li, "Segment anything in medical images," Nature Communications, vol. 15, no. 1, p. 654, 2024.',
    "“Computational models of the Notch network elucidate mechanisms”. In: PLoS Computational Biology 5.5 (2009).",
    "arXiv preprint arXiv:1603.01887, 2016. In: Proceedings of the conference.",
]
BODY = [
    "The Chain-of-Thought (CoT) methodology, as proposed by (Wei et al., 2022), introduces step-by-step reasoning.",
    "Our model improves accuracy by 4.2 points over the 2023 baseline on ImageNet.",
    "Since 2019, the detector has recorded 1.2 million events with a trigger efficiency of 98%.",
    "Gibbard's theorem (1973) states that every non-dictatorial voting method is manipulable.",
    "",
]


@pytest.mark.parametrize("text", ENTRIES)
def test_reference_entries_are_detected(text):
    assert is_bibliography_entry(text)


@pytest.mark.parametrize("text", BODY)
def test_body_sentences_are_kept(text):
    assert not is_bibliography_entry(text)


def test_every_filter_tier_drops_entries():
    from rag_gt.allpdf.filter_adaptive import _minimal_reject, _relaxed_reject
    from rag_gt.core.types import Fact
    from rag_gt.facts.domain_filter import fact_domain_reject_reason

    f = Fact(fact_id="d_F1", text=ENTRIES[0], role="definition")
    assert fact_domain_reject_reason(f)   # strict (NARRATIVE / TEXTBOOK)
    assert _relaxed_reject(f)             # ISO_STANDARD / REPORT
    assert _minimal_reject(f)             # UNKNOWN
    body = Fact(fact_id="d_F2", text=BODY[0], role="definition")
    assert _minimal_reject(body) is None
