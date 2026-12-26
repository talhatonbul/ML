# EDL-PFIN’de top jet kararının iç hesaplaması

## 1. Kısa özet

İlk üç aşamada özgün EDL-PFIN checkpoint’i yerel CPU’da çalıştırıldı ve bir jetin tek bir kenarına, komşuluğuna ya da parçacık temsiline ayrı müdahale yapılabildiği doğrulandı. Dördüncü aşamada 4.000 ayrı kalibrasyon jeti kullanıldı ve 12.000 bağımsız test jetinde 32 koşul tamamlandı.

Top jetlerinde yalnızca baştaki iki parçacık arasındaki AB kenarını kapatmak, ortalama top skorunu **+0,20 yüzde puan** değiştirdi. AB açıkken A/B’nin diğer kenarlarını kapatmak skoru **−13,38 puan** değiştirdi. Uçlardaki ΦI2 çıktıları ve doğrudan Φ dalı da skora ayrı ayrı etki etti. Komşuluk müdahalesiyle kaybedilen etkileşim temsilinin dört kalibrasyon doğrultusundaki kısmını geri yüklemek, E2’de kaybedilen **1.089 nominal top kabulünün 1.060’ını** geri getirdi. Aynı koşul QCD yanlış kabulünü %5,20’den %5,97’ye çıkardı. Bulgular sabit modelin hangi hesaplama yollarına duyarlı olduğunu gösteriyor.

## 2. Fizik problemi

Bir jet, yüksek enerjili bir saçılma ya da bozunmadan gelen parçacıkların kümelenmiş ölçümüdür. Bu benchmark’ta sinyal, hadronik top bozunması içeren simülasyon jetleri, arka plan ise QCD kuark ve gluon jetleridir. Topun bozunma ürünleri yüksek momentumda aynı jet içinde toplanabilir. Sınıflandırıcı jet bileşenlerinin dört-momentumlarından bu iki sınıfı ayırmaya çalışır.

Bir parçacık çiftinin açısal uzaklığı $\Delta R$, daha yumuşak uçla ağırlıklandırılmış açısal ölçeği $k_T=\min(p_{T,i},p_{T,j})\Delta R$, pT paylaşımı $z_{\text{pay}}=\min(p_{T,i},p_{T,j})/(p_{T,i}+p_{T,j})$ ve değişmez kütlesi $m_{ij}$ çiftin fiziğini özetler. Fiziksel dilimlerde ham dört-momentumlar ve periyodik $\Delta\phi$ kullanıldı. Ağın kendi etkileşim girdileri ise yayımlanan kaynak kodun logaritma, düzenlileştirme ve kütlesiz kinematik hesabıyla korundu. [TopData referans verisi](https://zenodo.org/records/2603256), [Model kodu](https://github.com/FAIR4HEP/PFIN4UQAD/blob/2796c575b207b34d5833ee24e69011e6660132ba/model/UQPFIN.py)

## 3. Modelin çalışma prensibi

Model, özgün pT sırasındaki ilk 60 slotu alır. Her geçerli slotun girdisi $x_i=(p_{T,i}/\sum p_T,\,\eta_i-\eta_J,\,\phi_i-\phi_J)$ olup toplamlar aynı 60 slottan hesaplanır. Kenar ağı ΦI dört çift özelliğini 64 boyuta taşır. Geçerli çiftlerin kenar çıktıları iki uçta toplanır ve özgün $N_0$ ile bölünür. ΦI2, bu komşuluk özetiyle parçacığın kendi girdisini birlikte işler. Doğrudan Φ ve etkileşim ΦI2 çıktıları ayrı toplanır.

```mermaid
flowchart LR
    X["60 slot: xᵢ ve geçerlilik maskesi"] --> Phi["Doğrudan Φ · ΣΦ"]
    X --> Pair["Çift özellikleri · ΦI"]
    Pair --> Agg["Geçerli kenarları uçlarda topla / N₀"]
    Agg --> Phi2["xᵢ ile ΦI2 · ΣΦI2"]
    X --> Phi2
    Phi --> Latent["64 boyutlu z"]
    Phi2 --> Latent
    Latent --> F["Sabit F · e_QCD, e_top"]
    F --> EDL["α, S, p(top), u"]
```

$$
h_{ij}=\Phi_I(f_{ij}),\qquad
c_i=\frac{1}{N_0}\sum_{j:\,(i,j)\ \text{geçerli}} h_{ij},\qquad
z=\underbrace{\sum_i\Phi(x_i)}_{\Phi_\Sigma}
  +\underbrace{\sum_i\Phi_{I2}(x_i,c_i)}_{I_\Sigma}.
$$

$$
e=\operatorname{ReLU}(F(z)),\qquad
\alpha_k=e_k+1,\quad S=\alpha_{\rm QCD}+\alpha_{\rm top},\quad
p_k=\alpha_k/S,\quad u=2/S.
$$

Burada $u$ EDL belirsizlik kütlesidir (uncertainty mass). Sınıf 0 QCD, sınıf 1 top. Sabit F ağı, latent vektörü (latent representation) üç ara ReLU katmanı ve iki çıkış kanalı üzerinden işler. [EDL-PFIN makalesi §2–3](https://arxiv.org/html/2501.05656v1), [Özgün konfigürasyon](config/UQPFIN_topdata_nominal_1.0_baseline.json)

## 4. Literatürdeki bulgu ve araştırma sorumuz

2023 çalışmasının Şekil 18’i, en enerjik iki bileşen için etkileşim maskelemesinde top sınıfı tahmin olasılığında yaklaşık %15 düşüş bildiriyor. 2025 EDL çalışmasının Şekil 16’sı benzer koşul için yaklaşık %20 düşüş ve belirsizlikte hafif artış bildiriyor. Buradaki deney sonuçları mutlak **yüzde puan** olarak veriliyor. İki şeklin tarihsel çalıştırma zinciri ve tam örnek eşliği doğrulamaya açık. [2023 §5 ve Şekil 18](https://doi.org/10.1088/2632-2153/ace0a1), [2025 §6 ve Şekil 16](https://arxiv.org/html/2501.05656v1#S6)

Açık değerlendirme kodunun 719–724. satırlarında doğrudan Φ ve çift özellikleri önce hesaplanıyor. `masked_track`, döndürülen çift kimliğidir. Etkileşim dalına uygulanan asıl işlem `m[:, :, mask_index] = 0`. Bu maske iki uçla bağlantılı $2N-3$ geçerli kenarı ve iki uç ΦI2 çıktısını kapatıyor. P bu işlemi yeniden üretir. E1, sadece AB’nin ΦI çıktısına uygulanan ayrı bir müdahaledir. Böylece AB’nin tekil katkısı, komşuluk ve uç temsillerine duyarlılıktan ayrıştırılabiliyor. [EvalTools.py, satır 554–587 ve 686–762](https://github.com/FAIR4HEP/PFIN4UQAD/blob/2796c575b207b34d5833ee24e69011e6660132ba/evaluation/EvalTools.py)

Rai ve Ganguly’nin Particle Transformer çalışması, sıfırlama ve yol bazlı geri yükleme (path patching) yöntemlerinin jet etiketleyicilerinde nasıl kullanılabileceğini gösteriyor. Bu rapor kendi PFIN checkpoint’inde ölçülen etkilere dayanıyor. [Rai ve Ganguly, 2026](https://arxiv.org/abs/2605.09881)

## 5. Pilot · Aşama 1–3

Checkpoint 26/26 tensör ve 96.806 parametreyle, CPU’da `weights_only=True` ve `strict=True` kullanılarak yüklendi. Pilot için okunan 10.207.904 Zenodo baytı DESY test kopyasıyla eşleşti. Bağımsız 3.000 jetlik nominal pilot AUC’si **0,98505** [%95 GA 0,98167–0,98825] ve notebook referansı **0,983832** idi. 1.000 jetlik müdahale pilotunda e, p ve u ayrıştırması, açık kodla P eşliği ve tam geri yükleme sıfır sayısal fark verdi. Top ortalama Δp(top) sonuçları E1 için +0,60, E2 için −13,88, E3 için −13,42, P için −15,84 ve D için −9,95 puandı. Pilot dosyalarının hash’leri çalışma sonunda aynı kaldı. [Pilot raporu](PFIN_PILOT_RAPORU.md), [Pilot doğrulaması](results/verification.json), [Değişmezlik kaydı](results/stage4/pilot_integrity_before.json)

## 6. Kapsamlı deney · Aşama 4

Plan, yeni model çıktıları hesaplanmadan önce sabitlendi. H1 tekil AB kenarının baskın olmasını, H2 AB dışındaki komşuluğun baskın olmasını, H3 ise uç ΦI2 ve doğrudan Φ yollarının bağımsız etkisini sınadı. 404.000 satırlı Zenodo test dosyasından 20 ayrı pencere ve 22.000 aday satır alındı. Girdi kontrolünde sekiz kopya kayıt dışlandı. 2.000 top + 2.000 QCD kalibrasyon, 6.000 top + 6.000 QCD analiz için ayrıldı. Özgün satır ofsetleriyle bu iki örneklemin ve önceki 5.500 jetlik pilot havuzunun ayrılığı doğrulandı. [Plan](results/stage4/PLAN.md), [Kopya ayıklama eki](results/stage4/PLAN_EKI.md), [Örneklem kaydı](results/stage4/sample_identity.json)

| Koşul | İşlem | Sınanan karşıtlık |
|---|---|---|
| B0 | Nominal ileri geçiş | Aynı jetin ortak referansı |
| E1 | Yalnız AB kenarının ΦI çıktısını kapat | Tek çiftin etkisi |
| E2 | AB açık, A/B’nin diğer $2N-4$ kenarını kapat | AB dışındaki komşuluk |
| E3 | A/B’nin tüm $2N-3$ kenarını kapat | Sıfır komşulukla uçların ΦI2 hesabı |
| P | E3 ve iki uç ΦI2 çıktısını kapat | Uç çıktılarını ayrıca silme |
| D | İki doğrudan Φ çıktısını kapat | Doğrudan parçacık dalı |
| R | Kenarları, uç çıktılarını veya dal toplamını kısmen ya da tamamen geri getir | Hangi hesaplama yolunun skoru geri taşıdığı |

Aynı jetlerde rastgele tek kenar, eşit sayıda rastgele kenar, rastgele iki uçlu komşuluk ve fizikçe yakın iki uçlu kontrol uygulandı. Son kontrol, A/B dışından pT payı, ΔR, kT, $z_{\rm pay}$ ve çift kütlesine göre en yakın beş aday arasından seçildi. E1/E2/E3/P ayrıca 60 saklı slot içinde enerjiye göre seçilen uçlarla çalıştırıldı. Jet kütlesi, jet pT’si ve parçacık sayısı için tam 200 slot kullanıldı. Fizik dilimlerinin sınırı kalibrasyon tertillerinden geldi.

Kalibrasyon top jetlerinde E2’nin çıkardığı $I_\Sigma$ değişimleri merkezlemesiz tekil değer ayrışımına (SVD) tabi tutuldu. İlk dört doğrultu sabitlendi. Analizde, jetin kayıp temsilinin bu uzaya izdüşümü ve dik tümleyeni ayrı ayrı geri eklendi. Eşit normlu rastgele kontrol için, aynı dört boyutlu uzaya dik dört rastgele ekleme yapıldı. Son F ve karşı dal her geri yükleme koşulunda aynı tutuldu. Birincil top karşıtlıkları için 2.000 eşli jet bootstrap tekrarından normal %95 GA ve ayrıca aile için eşzamanlı %95 GA hesaplandı. [Kalibrasyon](results/stage4/calibration.json), [İstatistik protokolü](results/stage4/statistics_protocol.json)

Özgün ve ayrıştırılmış modelin e, p, u farkı 12.000 jette sıfırdı. 64 jetlik ön denemede açık değerlendirme kodu eşleşti. Padding kenarı bulunan 9.010 jette kontrol çıktısı birebir korundu. 32 koşulun 384.000 kaydı, dal toplamları, kenar sayımları ve sabit F çıktıları doğrulandı. [Koşu kontrolleri](results/stage4/analysis_checks.json), [Bağımsız doğrulama](results/stage4/verification.json)

## 7. Sonuçlar

### 7.1. Olasılık, kanıt ve latent değişimi

B0 ortalama p(top) değeri top jetlerinde %87,74, QCD’de %10,32 idi. Aşağıdaki değişimler aynı jette B0’a göre yüzde puandır. Köşeli parantezler ortalamanın eşli %95 güven aralığını gösterir. [Sınıf bazında ortalama ve medyanlar](results/stage4/class_effects.csv)

| Koşul | Top ort. Δp(top) [%95 GA] | QCD ort. Δp(top) [%95 GA] |
|---|---:|---:|
| B0 | 0,00 | 0,00 |
| E1 | +0,20 [+0,11, +0,30] | +0,42 [+0,34, +0,51] |
| E2 | −13,38 [−13,83, −12,89] | −0,92 [−1,19, −0,63] |
| E3 | −13,10 [−13,59, −12,60] | −0,46 [−0,74, −0,16] |
| P | −15,39 [−15,89, −14,86] | −1,50 [−1,77, −1,21] |
| D | −10,48 [−10,85, −10,11] | +0,81 [+0,57, +1,04] |

| Koşul | Δe(top) Top / QCD | Δe(QCD) Top / QCD | Δu Top / QCD | Ortalama L2 latent farkı Top / QCD |
|---|---:|---:|---:|---:|
| E1 | +0,21 / +0,04 | −0,01 / −0,98 | −0,003 / +0,002 | 2,80 / 2,33 |
| E2 | −15,20 / +0,04 | +0,51 / −43,46 | +0,158 / −0,014 | 13,78 / 11,92 |
| E3 | −14,55 / +0,07 | +0,67 / −55,38 | +0,146 / −0,011 | 13,86 / 12,08 |
| P | −15,47 / +0,00 | +0,58 / −37,64 | +0,165 / −0,019 | 14,01 / 12,25 |
| D | −15,71 / −0,11 | +0,16 / −55,61 | +0,158 / +0,031 | 5,67 / 8,83 |

E1–P’de latent farkın tamamı $I_\Sigma$ dalında, D’de tamamı $\Phi_\Sigma$ dalında oluştu. Top jetlerinde E2, F’nin üç ReLU katmanında sırasıyla ortalama 8,04, 11,30 ve 10,34 kapının durumunu değiştirdi. Jet bazında $p_{\rm top,1}-p_{\rm top,0}=(\bar\alpha_{\rm QCD}\Delta e_{\rm top}-\bar\alpha_{\rm top}\Delta e_{\rm QCD})/(S_0S_1)$, burada çizgi iki koşulun ortalamasını gösterir. E2’nin **−13,38** puanlık top etkisinin **−10,64** puanı top kanıtı, **−2,74** puanı QCD kanıtı teriminden geldi. Ayrıca $\Delta u=-2\Delta S/(S_0S_1)$. Bu ayrım jet başına uygulanır. Sınıf ortalamasındaki kanıt değişimleri tek başına ortalama skor değişimini belirlemez. [Jet bazında kanıt dökümü](results/stage4/per_jet.csv.gz), [Saklanan ΦΣ, ΦI2Σ, z ve F çıktıları](README.md#buyuk-ciktilar)

### 7.2. Rastgele kontroller ve geri yükleme

Top jetlerinde rastgele tek kenar, aynı sayıda rastgele kenar ve rastgele komşuluk sonuçları sırasıyla **−0,01**, **−0,56** ve **+0,46** puandı. Fizikçe en yakın komşuluk kontrolü tam örneklemde −4,09 puan verdi. Önceden tanımlanan ortak destekte 895 top ve 536 QCD jeti vardı. Bu top alt grubunda E3−eşlenmiş komşuluk farkı **−3,14** puandı [%95 GA −4,01, −2,25]. Ortak destekte de kontrol çiftlerinin log pT payı, özgün AB’ye göre top jetlerinde ortalama 1,06 kalibrasyon standart sapması daha düşüktü. [Eşleme dengesi](results/stage4/match_balance.csv), [Kontrollerin güven aralıkları](results/stage4/paired_contrasts.csv)

![Müdahale ve rastgele kontrol etkileri](results/stage4/01_mudahale_etkileri.png)

*Şekil 1. Noktalar sınıf ortalaması, çubuklar %95 eşli güven aralığıdır. Fizikçe yakın kontrol çubuğu tam örneklemi gösterir.*

E3’e yalnız AB’yi geri eklemek top skorunu **−0,28** puan değiştirdi. AB dışındaki kenarları geri eklemek **+13,30** puan kazandırdı. P’ye yalnız AB’yi geri eklemek etkisiz kaldı, çünkü bu kenar iki kapalı ΦI2 ucuna gidiyor. P’ye nominal uç ΦI2 çıktıları geri geldiğinde **+11,57** puan, bütün kenarlar geri geldiğinde **+9,87** puan kazanıldı. İkinci işlemde uçlar kapalı tutuldu. E2/P için nominal etkileşim toplamı ve D için nominal doğrudan toplam geri yüklendiğinde e, p, u B0’a birebir döndü. [Eşli geri yükleme karşıtlıkları](results/stage4/paired_contrasts.csv)

Kalibrasyondaki dört doğrultu, bağımsız testteki E2 kayıp vektörlerinin kare L2 büyüklüğünün top için **%89,25**’ini, QCD için **%57,90**’ını yakaladı. Birinci eksen, top değişiminin tek başına %75,62’sini taşıdı ve en yüksek mutlak yükleri 31, 37 ve 35 numaralı 0-tabanlı latent kanallardaydı. Top skorunda E2’ye göre dört ekseni geri eklemek **+13,71** puan [%95 GA +13,22, +14,18], dik tümleyeni eklemek **−2,16** puan, eşit normlu rastgele yönleri eklemek ortalama **−5,49** puan etkiledi. Dört eksenin rastgele kontrol üzerindeki eşli farkı **+19,20** puandı [%95 GA +18,63, +19,77]. Bu ölçüm doğrultunun önemini gösteriyor. Tam etkileşim toplamı ve kısmi eklemeler ayrı koşullardır. [Doğrultu ölçümleri](results/stage4/direction_summary.csv), [Jet başına doğrultu katsayıları](results/stage4/direction_per_jet.csv)

![Geri yükleme ve EDL kanıtlarının skora katkısı](results/stage4/02_temsil_ve_kanit.png)

*Şekil 2. Solda geri yüklemelerin kendi müdahaleli referansına göre etkisi, sağda top jetlerinin Δp(top) değerine top ve QCD kanıtlarının cebirsel katkısı gösteriliyor. Çubuklar %95 GA’dır.*

### 7.3. Sabit karar eşiği

Kalibrasyon QCD örneğinden gelen eşik $p(\mathrm{top})>0{,}6035174$ ve kalibrasyon yanlış kabulü %4,95 idi. Tablodaki oranlar bağımsız testte aynı eşikte ölçüldü. [Tüm koşullarda karar geçişleri ve kurtarma sayıları](results/stage4/threshold_metrics.csv)

| Koşul | Top seçimi | QCD yanlış kabulü |
|---|---:|---:|
| B0 | %91,38 | %5,20 |
| E1 | %92,02 | %5,50 |
| E2 | %74,33 | %4,72 |
| E3 | %74,75 | %5,15 |
| P | %71,27 | %4,15 |
| D | %80,00 | %4,07 |
| E2 + dört doğrultu | %91,80 | %5,97 |
| P + nominal uç ΦI2 | %87,27 | %4,50 |
| P + tam geri yükleme | %91,38 | %5,20 |

E2’nin eşiğin altına indirdiği 1.089 nominal top kabulünden dört doğrultu 1.060’ını (%97,34), dik tümleyen 53’ünü, dört rastgele deneme ayrı ayrı 119–127’sini geri getirdi. P’nin kaybettirdiği 1.264 nominal top kabulünden uç ΦI2 geri yüklemesi 1.033’ünü, kenar geri yüklemesi 751’ini ve tam geri yükleme 1.264’ünü geri getirdi. Yardımcı ROC-AUC B0’da 0,98477, E1’de 0,98374, E2’de 0,96436, E3’te 0,96189, P’de 0,96378 ve D’de 0,97174 idi. [AUC tablosu](results/stage4/auc_by_condition.csv)

### 7.4. Uç sırası ve fiziksel dilimler

pT ve enerji sırası uç çiftini 775 top ve 237 QCD jetinde değiştirdi. Bu alt grupta enerjiye göre uç seçimi top jetlerinde E2, E3 ve P etkisini sırasıyla **−2,10**, **−2,16** ve **−2,13** puan daha aşağı çekti. Top için P farkının %95 GA’sı −3,27 ile −0,91 puan, E1 farkınınki −0,10 ile +0,58 puandı. QCD’de dört koşulun ilgili aralıkları sıfırı içerdi. [Sıra tanısı ve güven aralıkları](results/stage4/paired_contrasts.csv)

Top jetlerinde E2 etkisi düşük/yüksek AB kT tertillerinde **−9,97/−15,76** puandı (n=1.502/3.115). Jet kütlesinin orta/üst tertillerinde **−19,86/−8,56** puandı (n=2.558/3.424). En düşük kütle dilimindeki top sonucu yalnızca 18 jete dayanıyor. QCD’de E2 orta kütle tertilinde **−7,84** ve üst tertilde **+10,48** puan verdi (n=1.491/540). Böylece küçük QCD sınıf ortalamasının altında kütle dilimine göre yön değiştiren bir yanıt görüldü. Keşifsel taramada top jetlerinin E2 kayıp temsil normu ile jet kütlesinin Spearman katsayısı 0,37, AB çift kütlesininki 0,34 ve AB kT’ninki 0,30 idi. Bu ilişkiler aynı jetlerin kinematiğiyle birlikte değişen ölçümlerdir. [Dilim sınırları, örnek sayıları ve güven aralıkları](results/stage4/kinematic_slices.csv), [Keşifsel fizik ilişkileri](results/stage4/physical_associations_exploratory.csv)

![Top jetlerinde yedi fiziksel değişkenin tertil karşılaştırması](results/stage4/03_fizik_dilimleri_top.png)

*Şekil 3. Top jetleri için E1/E2/E3/P skor değişimleri. T1–T3 kalibrasyon tertilleri, yıldız n<100 ve çubuklar %95 GA’dır.*

![QCD jetlerinde yedi fiziksel değişkenin tertil karşılaştırması](results/stage4/04_fizik_dilimleri_qcd.png)

*Şekil 4. QCD jetleri için aynı analiz. Dikey eksen aralığı top grafiğinden farklıdır.*

## 8. Bilimsel değerlendirme

- **H1 desteklenmedi.** E1 ortalama top skorunu hafifçe yükseltti. Birincil eşzamanlı %95 aralık +0,07 ile +0,33 puandı. Kütle, açısal açıklık ve kT dilimleri E1 işaretinin bazı jet gruplarında değişebildiğini gösteriyor.
- **H2 desteklendi.** E2−E1 **−13,58** puandı (eşzamanlı %95 GA −14,22 ile −12,94). E3−rastgele komşuluk **−13,56** puandı (−14,23 ile −12,89). Eşlenmiş ortak destek içinde de E3 daha büyük düşüş verdi. Bu kanıt, önde gelen uçların AB dışındaki ilişkilerinin aynı sayıda rastgele kenardan daha etkili olduğunu gösteriyor. Fiziksel eşleme sonrası kalan pT payı farkı, bu farkın hangi kinematik özelliğe bağlanabileceğini sınırlıyor.
- **H3’ün iki bileşeni de desteklendi.** P−E3 **−2,29** puan (eşzamanlı %95 GA −2,40 ile −2,18), D−B0 **−10,48** puan (−10,98 ile −9,99) verdi. P’den nominal ΦI2 uç çıktılarını geri getirmek, E3’teki sıfır-komşuluk uç girdisini değerlendirmekten farklı bir müdahaledir. Nominal uç çıktıları çıkarılan kenar bilgisini de içerir. Dört doğrultunun yeniden eklenmesi ise etkileşim toplamının hangi kısmının F’de top kanıtı üzerinden skoru geri taşıyabildiğini gösterdi. [Birincil karşıtlık ailesi](results/stage4/primary_family_top.csv)

Bu sonuçlar tek checkpoint ve simüle edilmiş v0 TopData örneklemi için geçerli. Dört doğrultunun belirli bir fiziksel gözlenebilirle birebir eşliğine dair kanıt sınırlı. Fiziksel dilimler gözlemsel ve aynı değişkenler birbirleriyle ilişkili. Sıfırlama ve rastgele latent eklemeler eğitim dağılımı dışında aktivasyonlar üretebilir. Tarihsel makale şekillerindeki enerji sırası ve maske uygulaması ayrıca belgelendiğinde nicel karşılaştırma güçlenir.

## 9. Karar noktası

Mevcut kapsam, tek AB kenarı, komşuluk, uç temsili ve doğrudan Φ etkilerini aynı eğitilmiş ağda ayırmaya yeterli. Bu kapsamda proje, hangi müdahalenin hangi model içi yolu değiştirdiğini ölçümlerle sunabilir. Fiziksel mekanizma hakkında daha dar bir iddia istenirse tek sonraki deney, sıkı pT payı ve çift kinematiği ortak desteğinde seçilmiş gerçek komşuluk temsillerini aynı F’de kontrollü olarak yer değiştirmek ve dört doğrultudaki tepkiyi önceden belirlenmiş karşıtlıkla sınamaktır. Bu seçenek mevcut bulguları genişletir ve ortak destek kısıtını doğrudan ele alır.

## 10. Kaynaklar ve tekrar üretilebilirlik

- **Model.** Commit `2796c575b207b34d5833ee24e69011e6660132ba`, checkpoint blob `f1edee53c9915e3c2d58f1060c2659c43c0b8d7f`, 395.479 bayt. Checkpoint SHA256 `91988408da67f9218417e5bf42ac32991b610538dc010670df7f429cd57430b8`. [Sabit GitHub ağacı](https://github.com/FAIR4HEP/PFIN4UQAD/tree/2796c575b207b34d5833ee24e69011e6660132ba), [Model kaydı](results/stage4/model.json)
- **Veri.** Zenodo DOI `10.5281/zenodo.2603256`, v0 (2018_03_27), resmî test ayrımı. Yalnızca 39.845.888 baytlık HTTP aralıkları kullanıldı. Dosya geneli için yayımlanan MD5 ve indirilen her aralığın SHA256’sı kayıtta ayrı duruyor. [Zenodo](https://zenodo.org/records/2603256), [Aralık ve hash kaydı](results/stage4/data_ranges.json), [Örnek indeksleri](results/stage4/sample_index.csv)
- **Ortam.** Windows, Python 3.13.17, PyTorch 2.16.0+cpu, iki CPU iş parçacığı ve 16 jetlik batch. Kalibrasyon 17,89 s, 12.000 jetlik ana döngü 356,80 s duvar ve 708,63 s işlemci süresi aldı. Nominal modelin ana döngü içindeki ileri geçişleri 21,31 s sürdü. Ana süreçte tepe RAM (working set) 606,39 MiB idi. [Batch ölçümleri](results/stage4/timing.csv), [Koşu kaydı](results/stage4/analysis_checks.json), [Paket sürümleri](logs/environment-freeze.txt)
- **Kanıtlar.** [Jet başına 384.000 ölçüm](results/stage4/per_jet.csv.gz), [Latent ve dal tensörleri](README.md#buyuk-ciktilar), [Sınıf özetleri](results/stage4/class_effects.csv), [Eşli karşıtlıklar](results/stage4/paired_contrasts.csv), [Girdi ve sonuç doğrulaması](results/stage4/verification.json).

Proje kökünde PowerShell ile çalıştırma sırası aşağıdadır. `fetch` satırı, yerel test penceresini yeniden oluşturmak gerektiğinde çalıştırılır. Mevcut yerel aralık önbelleği yeniden kullanılır.

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONNOUSERSITE = '1'
$env:TEMP = (Resolve-Path tmp).Path
$env:TMP = $env:TEMP
$env:MPLCONFIGDIR = (Resolve-Path cache).Path
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$pfinPython = '.\.venv\Scripts\python.exe'

& $pfinPython -B -u src/stage4_data.py fetch
& $pfinPython -B -u src/stage4_data.py prepare
& $pfinPython -B -u src/stage4_run.py calibrate --batch 16 --threads 2
& $pfinPython -B -u src/stage4_run.py smoke --batch 16 --threads 2
& $pfinPython -B -u src/stage4_run.py analyze --batch 16 --threads 2
& $pfinPython -B -u src/stage4_stats.py
& $pfinPython -B -u src/stage4_figures.py
& $pfinPython -B -u src/stage4_verify.py
```

