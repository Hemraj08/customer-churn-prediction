import io, pandas as pd, pytest
from streamlit.testing.v1 import AppTest
from config import ROOT
from src.data_preprocessing import load
from src.prediction import load_bundle, predict

def test_data_and_prediction():
    df, b = load(), load_bundle()
    assert len(df)==7043 and df.TotalCharges.isna().sum()==11
    out = predict(df, b)
    assert out.churn_probability.between(0,1).all()
    again = pd.read_csv(io.StringIO(out.to_csv(index=False)))
    assert len(again)==len(df)
    with pytest.raises(ValueError): predict(pd.DataFrame({"x":[1]}), b)

def page(name, prefix=""):
    code = (ROOT/"app.py").read_text().split("pages = [")[0] + prefix + f"\n{name}()"
    return AppTest.from_string(code, default_timeout=60).run()

@pytest.mark.parametrize("name",["executive","analytics","single","batch","performance","business"])
def test_page(name):
    at = page(name); assert not at.exception and not at.error

def test_predict_button():
    at = page("single"); at.button[0].click().run()
    assert not at.exception and len(at.metric)==3

def test_upload():
    stub = "import io\nst.file_uploader=lambda *a,**k: io.StringIO(load().head(5).to_csv(index=False))"
    at = page("batch", stub); assert not at.exception and not at.error and len(at.dataframe)==1

def test_full_app():
    at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=60).run(); assert not at.exception
