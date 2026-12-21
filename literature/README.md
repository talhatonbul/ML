# LHC ve makine öğrenmesi kaynak havuzu

[Kaynakları aç](pool.json) · [Çalışma geçmişi ve elle başlatma](https://github.com/talhatonbul/ML/actions/workflows/lhc-pool.yml)

GitHub Actions her gün yaklaşık 17.17’de (İstanbul) ve main dalında collect.py değiştiğinde tarama başlatır. Elle başlatmak için Run workflow seçilir. ChatGPT, API anahtarı veya açık bir kişisel bilgisayar gerekmez.

## Kapsam

INSPIRE ve gerektiğinde arXiv üzerinden Higgs ve sistematikler, jetler, rekonstrüksiyon, tetikleme ve simülasyon taranır. Her başlıkta en yeni sayfa ve dönüşümlü olarak 2–9 arasından bir sayfa sorgulanır. Sayfa başına en fazla 30 sonuç istenir. Arşiv kapsamlı değildir. Yalnızca değişiklik olduğunda havuz güncellenir. Tüm sorgular başarısızsa eski dosya korunur. Kısmi sorunlar için çalışma günlüğünü inceleyin.

İlk dört kayıt elle seçilmiş arXiv bağlantılarıdır. Konu etiketleri arama grubunu gösterir. signals alanındaki data, comparison ve control sırasıyla veri erişimi, karşılaştırma ve kontrolle ilişkili metin ipuçlarıdır. Bunlar doğrulanmış veri erişimi veya bilimsel değer ölçüsü değildir. Boş alanlar eleme nedeni sayılmaz. Aynı DOI veya arXiv kimliği eşleştirilir. Çelişkili kimlikler günlükte belirtilir.

Yalnızca bibliyografik bilgiler ve etiketler herkese açıktır. Özel değerlendirmeler buraya yazılmaz. Araştırma ajanı bu dosyayı ayrı bir zamanlamayla okur.

## Yerel kullanım

Depo kökünde Python 3.10 veya üstüyle çalıştırın. Ek paket gerekmez. Yerel çalıştırma GitHub'a gönderim yapmaz.

```sh
python -m unittest discover -s literature
python literature/collect.py
```
