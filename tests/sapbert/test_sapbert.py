from renci_ner.core import AnnotationProvenance
from renci_ner.services.linkers.babelsapbert import BabelSAPBERTAnnotator


# Unlike the BioMegatron and Bagel tests, this one deliberately fails rather than
# skips when sap-qdrant can't be reached: CI can reach it, so a failure here is how
# we find out the SAPBERT service is down. Don't turn it into a pytest.skip().
#
# While sap-qdrant is down, mark it xfail instead, only for request errors so a wrong
# answer still fails:
#     @pytest.mark.xfail(raises=requests.exceptions.RequestException, reason=...)
# xfail_strict in pyproject.toml makes the test fail again once the service is back,
# and that failure is the signal to remove the marker.
def test_check():
    """Check that BabelSAPBERT can be used to annotate a single word."""
    sapbert = BabelSAPBERTAnnotator()
    result = sapbert.annotate("brain", {"limit": 11})
    assert result.text == "brain"
    annotations = result.annotations
    assert len(annotations) == 11
    top_annot = annotations[0]
    assert top_annot.label == "brain"
    assert top_annot.id == "UBERON:0000955"
    assert top_annot.type == "biolink:GrossAnatomicalStructure"
    assert top_annot.provenance == AnnotationProvenance(
        name="BabelSAPBERT", version="0.1.0", url="https://sap-qdrant.apps.renci.org"
    )
