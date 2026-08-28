# Meme Kanseri Teşhis Demosu

Wisconsin Diagnostic Breast Cancer (WDBC) veri setiyle eğitilmiş bir sınıflandırma modelinin (Logistic Regression) canlı Streamlit demosu. Hücre çekirdeği ölçümlerinden tümörün iyi huylu (benign) mu kötü huylu (malignant) mu olduğunu tahmin ediyor.

**Bu bir portföy/eğitim projesidir, gerçek bir tıbbi teşhis aracı değildir.**

## Yerelde çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model dosyaları

`models/en_iyi_model.joblib` ve `models/feature_names.joblib` dosyaları, `proje1_meme_kanseri.ipynb` notebook'unun sonundaki kayıt hücresinden üretildi (Logistic Regression, hiperparametre optimizasyonu sonrası test setinde ~%98 doğruluk, ~%99.5 ROC-AUC).


## Canlı Demo

https://meme-kanseri-demo-7dvtwezmkbq2hd9to677xq.streamlit.app
