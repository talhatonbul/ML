# LHC + Makine Öğrenmesi Kaynak Toplama ve Kanıt Havuzu (Bileşen 1)

Bu dizin, İTÜ Fizik Mühendisliği lisans makine öğrenmesi araştırma sisteminin **birinci bileşenini** (deterministik, yapay zekâ modelinden ve ücretli API'lerden tamamen bağımsız makale bulma, kanıt çıkarma ve kuyruk örnekleme kodunu) içerir.

Kod bilimsel özgünlük kararı vermez; geniş, temizlenmiş ve makine tarafından okunabilir bir kaynak havuzu oluşturarak araştırma ajanının iş yükünü azaltır ve kullanıcı tarafından ajandan bağımsız olarak çalıştırılabilir.

## Kapsam ve Taranan Kaynaklar

Aramalar başta **ATLAS, CMS, ALICE, LHCb** (ve TOTEM, LHCf, MoEDAL, FASER, SND@LHC) olmak üzere LHC deneyleri, 11 farklı fizik/uygulama alanı (parçacık tanımlama, jet etiketleme, olay sınıflandırma, rekonstrüksiyon, iz rekonstrüksiyonu, anomali tespiti, tetikleme, kalibrasyon, enerji/momentum tahmini, fiziksel parametre tahmini, simülasyon ve veri analizi) ve çeşitli ML mimarileri üzerinden dengeli biçimde çeşitlendirilir. Yorumlanabilirlik / XAI / SHAP anahtar kelimeleri seçim koşulu değildir.

Kod erişilebildiği ölçüde 7 açık bilimsel kaynaktan yararlanır:

1. **INSPIRE-HEP** (`inspirehep.net/api/literature` — ön baskılar, hakemli bilimsel dergiler, konferans bildirileri, deneylerin resmî kamuya açık notları, CDS/HEPData bağlantıları ve şekil açıklamaları)
2. **arXiv** (`export.arxiv.org/api/query` — `hep-ex`, `hep-ph`, `physics.data-an`, `physics.ins-det`, `nucl-ex`, `nucl-th`, `hep-th` kategorileriyle sınırlandırılmış)
3. **CERN Document Server — CDS** (`inspirehep.net/api/literature?q=external_system_identifiers.schema:CDS...` üzerinden resmî CC0 indeks — doğrudan `cds.cern.ch/search` arayüzü Anubis bot koruması arkasında olduğundan atlanarak CDS kimlikleri, deney notları ve bağlantılar resmî INSPIRE API üzerinden çekilir)
4. **HEPData** (`inspirehep.net/api/data` resmî HEPData veri indeksi — doğrudan `hepdata.net/search` betik istemcilere HTTP 403 döndürdüğünden HEPData DOI'leri, veri bağlantıları ve yayın eşleşmeleri resmî INSPIRE Data API üzerinden çekilir)
5. **CERN Open Data** (`opendata.cern.ch/api/records` — açık çarpışma/simülasyon veri kümeleri ve analiz yazılımları)
6. **Zenodo** (`zenodo.org/api/records` — açık veri kümeleri, eğitilmiş model ağırlıkları ve bilimsel yazılımlar)
7. **GitHub Açık Bilimsel Kod Depoları** (`api.github.com/search/repositories` — açık kaynak LHC ML kod depoları ve arXiv/DOI çapraz bağlantıları)

Tam metin çıkarımı için önce **arXiv / INSPIRE açık erişim PDF** (`pdftotext`) denenir; PDF veya `pdftotext` kullanılamadığında standart kütüphane tabanlı **arXiv HTML** yedek okuma mekanizması devreye girer.

## Üretilen Makine Okunabilir Dosyalar

- **[pool.json](pool.json)** — Birikimli kaynak havuzu. Başlık, yazarlar/işbirliği, yayın tarihi, arXiv ve DOI kimlikleri (`10.48550/arXiv.*` ön baskı DOI'leri dergi DOI'leriyle çakışmayacak biçimde normalize edilir), CDS/INSPIRE/HEPData kimlikleri, yayın türü (dergi, konferans, deney notu, ön baskı, veri/kod kaydı), özet, ilgili LHC deneyi, çalışma rejimi (`collision_data`, `lhc_simulation`, `benchmark`), fizik problemi ve model ifadeleri, veri kümesi / açık kaynak kod / model ağırlığı / ek materyal / ilgili kaynak bağlantıları, tam metin erişim durumu ve erişim geçmişini (`access_history`) tutar. Erişilemeyen alanlar uydurulmaz, `"unknown"` olarak işaretlenir.
- **[evidence.json](evidence.json)** — Yayın başına metinsel kanıt kayıtları. Yöntem (`methods`), sonuç (`results`) ve ek materyal (`supplementary`) bölüm başlıkları/sayfaları/alıntıları, şekil ve tablo açıklamaları (`captions`), sınıflandırılmış URL'ler ve model davranışına ilişkin **13 mekanik işaret kategorisi** (`conditional_variation`, `unexpected_results`, `feature_sensitivity`, `subgroup_behavior`, `input_perturbation`, `ablation_experiment`, `error_analysis`, `model_representations`, `generalization_issues`, `sim_data_discrepancy`, `systematic_uncertainties`, `learned_physics_relations`, `author_limitations`) için eşleşen ifade, metin kesiti (`snippet`), konum (`location`) ve kaynak bağlantısını (`source_url`) içerir.
- **[queue.json](queue.json)** — Son tarama özeti ve araştırma ajanı için katmanlı inceleme kuyruğu:
  - **%35 `behavior_signals`**: Açıklanmaya değer model davranışına ilişkin mekanik işaretler bulunan çalışmalar
  - **%25 `resource_access`**: Veri, model ağırlığı veya açık kaynak kod erişimi açısından olumlu işaretler bulunan çalışmalar
  - **%15 `diversity`**: Farklı LHC deneylerini, fizik problemlerini, çalışma rejimlerini ve model mimarilerini temsil eden çalışmalar
  - **%10 `incomplete_info`**: Bilgisi eksik ancak LHC + ML kapsamında ilgili olabilecek çalışmalar
  - **%15 `low_priority_audit`**: Mekanik önceliklendirmenin gözden kaçırmış olabileceği alt üçte birlik gruptan rastgele seçilen çalışmalar (düşük öncelikli kayıtlar `pool.json` içinden silinmez)

## Otomatik Tarama Kontrolü (GitHub Actions)

[GitHub Actions iş akışı](https://github.com/talhatonbul/ML/actions/workflows/lhc-pool.yml) her saat `02, 12, 22, 32, 42, 52` dakikalarında kontrol yapar:
- `literature/scan-request.txt` içindeki UTC zaman damgası son **75 dakika** içindeyse otomatik tarama çalışır ve güncellenen `pool.json`, `evidence.json`, `queue.json` dosyalarını depoya yükler.
- Araştırma ajanı 10 güçlü adaya ulaştığında `literature/scan-request.txt` dosyasına `STOP` yazar; `STOP` kaydı otomatik taramayı durdurur.
- Kullanıcı istediğinde GitHub Actions üzerinden **Run workflow** (`workflow_dispatch`) ile veya yerelde komut satırından ajandan bağımsız olarak çalıştırabilir.

## Yerel ve Bağımsız Kullanım

Gereksinimler: Python 3.10+ (standart kütüphane) ve PDF metin çıkarımı için isteğe bağlı Poppler (`pdftotext`).

```sh
# Birim testleri ve çevrimdışı PDF entegrasyon testi
python3 -m unittest discover -s literature -v
python3 literature/smoke.py

# Karma tarama (yeni yayın keşfi + mevcut havuz zenginleştirme)
python3 literature/collect.py --mode mixed --limit 50 --minutes 10

# Deterministik tohumla çalıştırma ve güncellenen havuzu GitHub'a yükleme
python3 literature/collect.py --mode mixed --limit 30 --minutes 8 --seed 42 --push
```
