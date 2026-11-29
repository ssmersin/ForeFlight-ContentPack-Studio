# 02. Adım — Grid Tespiti ve Georeferanslandırma Planı

**Durum:** Uygulama planı  
**Hedef dal:** `main`  
**Kapsam:** Aerodrome Diagram sayfalarının grid tespitinden GeoPDF üretimine kadar tek işleme akışında hazırlanması.

## 1. Tasarım kararı

Georeferanslandırma, grid tespitinden bağımsız olarak kullanıcı tarafından ayrıca başlatılan bir PDF aşaması olmayacaktır. Her sayfa tek kez açılacak; grid tespiti başarıyla tamamlandığında aynı sayfa işleme oturumu içinde georeferans hesabı ve GeoPDF üretimi yürütülecektir.

Grid tespiti ve georeferans hesaplaması kod seviyesinde ayrı sorumluluklar olarak tutulacaktır. Böylece algoritmalar bağımsız test edilebilir ve ileride değiştirilebilir; ancak PDF sayfası yeniden açılmadan art arda çalışırlar.

## 2. Hedef işlem akışı

Her sayfa için:

1. Kaynak PDF sayfasını aç.
2. Mevcut yönlendirme/rotasyon işlemini uygula ve işlem gören sayfanın gerçek geometrisini belirle.
3. Grid eksenlerini, çizgilerini ve koordinat etiketlerini tespit et.
4. LAT/LONG ve varsa CALCULATED grid sonuçlarını mevcut tespit çıktısından al.
5. Güvenilir grid kesişimlerini coğrafi kontrol noktalarına dönüştür.
6. Sayfaya özel georeferans dönüşümünü hesapla.
7. Dönüşüm kalitesini ve kontrol noktası artıklarını (residual) doğrula.
8. Kontroller başarılıysa GeoPDF geospatial metadata'sını üret ve PDF'yi kaydet.
9. PDF'yi yeniden açarak metadata ve sayfa bütünlüğünü doğrula.
10. Sonucu manifest/rapora yaz, sayfayı kapat ve sonraki sayfaya geç.

Grid tespiti başarısızsa veya güvenilir bir dönüşüm kurulamıyorsa GeoPDF üretilmiş gibi işaretlenmeyecek; sayfa hata ya da manuel kontrol sonucuyla raporlanacaktır.

## 3. Sayfa boyutları ve koordinat sistemleri

**Sabit sayfa genişliği/yüksekliği kullanılmayacaktır.** Her sayfanın ölçüleri, rotasyon/yönlendirme işlemi tamamlandıktan sonra o sayfanın gerçek PDF geometrisinden okunacaktır.

Uygulama şu kurallara uymalıdır:

- Her sayfa kendi `width` ve `height` değerleriyle işlenir.
- Yatay ve dikey sayfalar için ortak/sabit ölçü varsayılmaz.
- 90° ve 270° rotasyonların genişlik-yükseklik üzerindeki etkisi hesaba katılır.
- Rotasyonun sayfa içeriğini fiziksel olarak yeniden oluşturup oluşturmadığı veya yalnızca PDF `/Rotate` bilgisini değiştirip değiştirmediği mevcut kod üzerinden kesinleştirilir.
- Grid tespitinin kullandığı piksel/ROI koordinat sistemi ile PDF user-space koordinat sistemi açıkça tanımlanır.
- ROI, görüntü, PDF sayfası ve GeoPDF yerel koordinatları arasındaki dönüşümler sayfaya özgü ölçüler ve dönüşüm matrisleriyle yapılır.
- PDF sayfa koordinatları ile görüntü koordinatları arasındaki Y ekseni yönü ve olası sayfa rotasyonu açıkça hesaba katılır.
- GeoPDF `/BBox`, `/LPTS` ve `/GPTS` değerleri ilgili sayfanın gerçek geometrisiyle tutarlı olmalıdır.

Örnek olarak 842 × 595 point boyutundaki bir sayfanın 90° döndürülmesi sonucunda 595 × 842 point geometrisi oluşabilir. Bu yalnızca örnektir; bu ölçüler hiçbir sayfa için sabit değer olarak kodlanmayacaktır.

## 4. Georeferans hesabı

- Mümkün olan tüm güvenilir LAT/LONG grid kesişimleri kontrol noktası olarak kullanılacaktır; yalnızca sayfanın dört köşesine veya iki grid çizgisine dayanılmayacaktır.
- Her kontrol noktası, PDF sayfa koordinatı ile karşılık gelen coğrafi koordinatı (enlem, boylam) arasında eşleştirilir.
- Dönüşüm modeli, mevcut grid geometrisi ve haritanın projeksiyon özellikleri incelendikten sonra seçilir. Model seçimi varsayımla sabitlenmez.
- Aykırı/hatalı kontrol noktaları tespit edilmeli; bunların dönüşümü bozması engellenmelidir.
- Hesaplanan dönüşümün kontrol noktalarındaki artık hataları ve genel kalite ölçütleri raporlanmalıdır.
- Eksik eksen çizgilerinin CALCULATED olarak tamamlanması, ancak mevcut Stage 02 algoritmasının ürettiği değerler ve güvenilirlik bilgisi korunarak kullanılmalıdır.
- Yeterli sayıda bağımsız ve güvenilir kontrol noktası yoksa otomatik GeoPDF üretimi durdurulmalıdır.

## 5. Datum ve koordinat referans sistemi

WGS84 / EPSG:4326 varsayılanı, kaynak aeronautical chart'ın datum bilgisi doğrulanmadan kesin kabul edilmeyecektir. Kaynak dokümandaki datum/projeksiyon bilgisi esas alınacak; GeoPDF `/GCS`, `/GPTS` ve ilgili metadata bu bilgiyle tutarlı oluşturulacaktır.

## 6. GeoPDF çıktısı

GeoPDF, PDF geospatial viewport/measure yapısını kullanarak üretilecektir. İlgili sayfada gerekli `/VP`, `/Measure`, `/GPTS`, `/LPTS`, `/GCS` ve `/BBox` ilişkileri ISO 32000 GeoPDF tanımlarına uygun şekilde yazılacaktır.

Çıktı, kaynak sayfa içeriğini ve görünümünü korumalı; yalnızca gerekli geospatial metadata eklenmelidir. Çok sayfalı PDF'lerde her sayfanın viewport ve koordinat eşlemesi kendi geometrisine göre oluşturulmalıdır.

## 7. Doğrulama ve hata yönetimi

Üretilen PDF yeniden açılarak en az şu kontroller yapılacaktır:

- PDF açılabiliyor ve sayfa sayısı/medya kutusu korunuyor mu?
- Her hedef sayfada geospatial viewport ve measure sözlükleri mevcut mu?
- `/GPTS` ve `/LPTS` eşleşmeleri geçerli, aynı sayıda ve doğru sırada mı?
- Sayfa köşeleri ve grid kontrol noktaları dönüşümle beklenen coğrafi konumlara geliyor mu?
- Sayfa rotasyonu ve gerçek genişlik/yükseklik metadata ile tutarlı mı?
- Kontrol noktası artık hataları tanımlı kabul eşiğinde mi?

Hata türleri ayrıştırılarak raporlanacaktır: grid tespit hatası, yetersiz kontrol noktası, datum/projeksiyon belirsizliği, dönüşüm kalite hatası, GeoPDF yazma hatası ve son PDF doğrulama hatası.

Otomatik doğrulama başarılı olsa bile ForeFlight üzerinde gerçek cihaz/uygulama testi ayrıca yapılmalıdır. Uygulama içi test yapılmadan ForeFlight uyumluluğu kesinleşmiş sayılmayacaktır.

## 8. Raporlama ve çıktı düzeni

Mevcut proje çıktı düzeniyle uyumlu olacak şekilde, 02. adım sonuçları altında en az şu bilgiler saklanmalıdır:

- Grid tespit sonuçları ve LAT/LONG/CALCULATED kaynak bilgileri
- Sayfanın rotasyon sonrası gerçek genişlik/yüksekliği
- Kullanılan koordinat dönüşümleri ve datum/projeksiyon bilgisi
- Kontrol noktaları, dönüşüm kalite ölçümleri ve hata/uyarılar
- GeoPDF dosya yolu ve son doğrulama sonucu

Önerilen mantıksal çıktı grupları:

- `02-Grid-Georeferencing/` — sayfa bazlı işlem/diagnostic verileri
- `02-Grid-Georeferencing/GeoPDF/` — başarılı GeoPDF dosyaları
- `02-Grid-Georeferencing/Validation/` — doğrulama raporları ve manifest

Bunlar mevcut klasörleme standardı incelenerek uygulamaya entegre edilecek; mevcut kullanıcı dosyaları gereksiz yere taşınmayacak veya yeniden adlandırılmayacaktır.

## 9. Kabul kriterleri

1. Her sayfa PDF işleme akışında yalnızca bir kez açılır.
2. Grid tespiti tamamlanınca georeferanslandırma aynı oturumda başlar.
3. Hiçbir sabit sayfa genişliği/yüksekliği varsayımı kullanılmaz.
4. Rotasyon sonrası gerçek sayfa geometrisi bütün dönüşümlerde korunur.
5. Güvenilir grid kesişimleri dönüşüm hesabında kullanılır ve kalite ölçümü raporlanır.
6. Yetersiz veya çelişkili veride hatalı GeoPDF üretmek yerine işlem güvenli biçimde durur.
7. Üretilen PDF yeniden açılarak geospatial metadata ve sayfa bütünlüğü kontrol edilir.
8. Testler yatay/dikey, farklı boyutlu ve 90°/180°/270° döndürülmüş sayfaları kapsar.
9. ForeFlight uygulamasında saha testi için doğrulanmış test dosyaları ve sonuç raporu hazırlanır.

## 10. Uygulama sırası

1. Güncel `main` dalındaki Stage 02 kodu ve rotasyon/koordinat akışını incele.
2. Sayfa ve ROI koordinat sistemlerini netleştir; mevcut grid tespit çıktısını değiştirmeden tüket.
3. Sayfa başına georeferans hesaplama modülünü ekle.
4. GeoPDF metadata yazımını aynı sayfa oturumuna bağla.
5. Geometrisi ve rotasyonu farklı test PDF'leriyle otomatik testleri çalıştır.
6. Tanılama, GeoPDF ve doğrulama raporlarını Dropbox `/foreflight` klasörüne koy.
7. Test sonuçlarını değerlendir; başarısızlıkları gider ve ancak doğrulama sonrasında uygulama commit'lerini oluştur.

**Not:** Bu doküman uygulama planını sabitler; tek başına georeferanslandırma veya GeoPDF üretiminin kodlandığı ya da test edildiği anlamına gelmez.
