test_X = [
    # 1
    "Organ Nakli Hizmetleri Yönetmeliği, Radyoloji Hizmetleri Yönetmeliği ve Sağlık Hizmetleri Temel Kanununun amaçları nelerdir?",
    # 2
    "Beyin ölümüne hangi uzmanlık dallarından kaç hekim karar verir? Bu hekimlerin aynı hastane kadrosunda bulunması zorunlu mudur?",
    # 3
    "Radyoloji merkezlerinde kullanılan cihazlar hangi gruplara ayrılır ve iyonlaştırıcı radyasyon kaynağı içeren cihazlar nelerdir?",
    # 4
    "Tabip ve uzman tabiplerin Devlet hizmeti yükümlülüğü süreleri ilçelerin sosyo-ekonomik gelişmişlik gruplarına göre kaç gündür?",
    # 5
    "Elektronik ortamda organ bağışı nasıl yapılır? Kişinin organ bağışı beyanı yoksa ölüden organ alınması için kimlerin muvafakati aranır?",
    # 6
    "Manyetik rezonans görüntüleme cihaz odasının girişinde ve giyinme kabinlerinde hangi fiziki şartlar sağlanmalıdır?",
    # 7
    "Organ nakli yönetmeliği, radyoloji yönetmeliği ve Sağlık Hizmetleri Temel Kanunu hangi kurum, kuruluş ve kişileri kapsar?",
    # 8
    "Ruhsat veya izin alınmamış ilaçların üretimi ile ilaçların bilimsel araştırma amacıyla insan üzerinde kullanımı hakkında kanun ne öngörür?",
    # 9
    "Tercihli bağış kimlere yapılabilir? Çapraz nakil nasıl gerçekleştirilir ve Bakanlık sistemi dışında çapraz nakil eşleştirmesi yapan merkeze ne olur?",
    # 10
    "Radyoloji merkezi açmadan önce alınması gereken ön izin belgesi kimler tarafından başvurulur ve hangi durumda iptal edilir?",
    # 11
    "Tıpta uzmanlık eğitimini kimler verebilir? Eğitim ve araştırma hastanelerinde sözleşmeli eğitim görevlisi çalıştırmanın süre ve ücret sınırları nelerdir?",
    # 12
    "İzin almadan organ nakli merkezi açmanın veya ruhsatsız radyoloji/sağlık hizmeti vermenin yaptırımları nelerdir?",
    # 13
    "Canlı vericiden organ nakli hangi koşullarda ve kimlerden yapılabilir? Alıcının bekleme listesinde en az ne kadar beklemesi gerekir?",
    # 14
    "Radyoloji merkezi ruhsat veya faaliyet izin belgesi başvurusu nasıl değerlendirilir ve belge düzenlendikten sonra bir yıl içinde faaliyete geçilmezse ne olur?",
    # 15
    "Devlet hizmeti yükümlüsü personelin atama süreci nasıl işler ve tıp fakülteleri mezunlarını Sağlık Bakanlığına kaç gün içinde bildirmelidir?",
    # 16
    "Organ Nakli Değerlendirme Etik Komisyonu kimlerden oluşur, ne sıklıkla toplanır ve verdiği kararlar ne kadar süre geçerlidir?",
    # 17
    "Mesleğini serbest icra eden radyoloji uzmanının açtığı merkez nereye taşınabilir, hangi kurumlarla birleşebilir ve taşınma ne kadar sürede tamamlanmalıdır?",
    # 18
    "Organ nakli, radyoloji ve genel sağlık hizmetlerinde reklam ve tanıtım faaliyetlerine ilişkin sınırlamalar ve yaptırımlar nelerdir?",
    # 19
    "Devlet hizmeti yükümlülüğünü tamamlamayan tabipler uzmanlık eğitimine başlayabilir mi? Aile hekimliğinde geçen süreler yükümlülükten sayılır mı?",
    # 20
    "Organ Nakli Değerlendirme Etik Komisyonu kararlarına nasıl itiraz edilir ve Ulusal Organ Nakli Etik Kurulu itirazları nasıl karara bağlar?",
    # 21
    "Radyoloji sonuç raporlarında hangi bilgiler yer almalıdır ve adli vaka kayıtlarının gizliliği nasıl sağlanır?",
    # 22
    "Devlet hizmeti yükümlüsü personel hangi hallerde ve ne kadar süreyle resen görevlendirilebilir? Harekât bölgelerinde geçen süreler nasıl hesaplanır?",
    # 23
    "Organ nakli, radyoloji ve genel sağlık hizmetlerinde kişisel sağlık verilerinin işlenmesi ve korunması nasıl düzenlenmiştir?",
    # 24
    "Canlı verici hakları koruyucusu olarak kimler görevlendirilebilir ve bu personelin bağımsızlığı nasıl sağlanır?",
    # 25
    "Radyoloji merkezinde merkez sorumlusu olan uzmanın çalışma şekli nedir? 60 yaşını dolduran veya engellilik oranı en az yüzde 60 olan radyoloji uzmanları için hangi istisna vardır?",
    # 26
    "Sağlık Bakanlığı sağlık tesisleri ile üniversiteler birlikte kullanım protokolünü nasıl yapar ve birlikte kullanımdaki tesislerde eğitim ve yönetim kimin sorumluluğundadır?",
    # 27
    "Organ nakli merkezlerinin planlamasında nüfusa göre kaç merkez öngörülür? Pankreas ve akciğer nakli merkezi açabilmek için hangi ek şartlar aranır?",
    # 28
    "Özel radyoloji merkezlerinde yabancı hekimler çalışabilir mi? Yurt dışında en az iki yıl çalışan radyoloji uzmanları için hangi planlama istisnası vardır?",
    # 29
    "Organ nakli merkezleri, radyoloji merkezleri ve genel olarak sağlık hizmetleri kim tarafından ve nasıl denetlenir?",
    # 30
    "İlaç ve tıbbi cihazların bilimsel araştırma amacıyla insanlar üzerinde kullanılabilmesi için hangi şartlar aranır?",
    # 31
    "Organ nakli merkezi planlamasında aynı organ türü için fazla başvuru olursa öncelik sırası nasıl belirlenir ve hak sahibi hastane ne kadar sürede faaliyete başlamalıdır?",
    # 32
    "Radyoloji merkezinde bulunması zorunlu personel kimlerdir? Özel hastane bünyesinde radyoloji merkezi açmak için hangi kadro şartı aranır?",
    # 33
    "Sağlık kurum ve kuruluşlarının, organ nakli merkezlerinin ve radyoloji merkezlerinin planlamasında hangi ilke ve kriterler esas alınır?",
    # 34
    "İnsanlar üzerindeki klinik araştırmalarda gönüllüler için sigorta zorunluluğu nasıl düzenlenir ve kurallara aykırı davranan destekleyici, araştırmacı ve etik kurullara hangi yaptırımlar uygulanır?",
    # 35
    "Organ nakli merkezinde sorumlu uzman ve sorumlu uzman yardımcısı için ek-2 puantaj tablosuna göre hangi puan şartları aranır?",
    # 36
    "Mesleğini serbest icra eden radyoloji uzmanının açtığı merkezde mesul müdür olacak kişinin taşıması gereken nitelikler ve görevleri nelerdir?",
    # 37
    "Sağlık çalışanlarına karşı görevleri sebebiyle işlenen suçlarda hangi cezai ve usuli düzenlemeler uygulanır?",
    # 38
    "Bakanlıkça belirlenen kayıtları tutmayan veya bildirim zorunluluğunu yerine getirmeyen sağlık kuruluşlarına ve organ nakli merkezi bulunan hastanelere hangi idari para cezası uygulanır?",
    # 39
    "Organ nakli merkezinde sorumlu uzman, sorumlu uzman yardımcısı veya organ ve doku nakli koordinatörü görevden ayrılırsa nasıl bir süreç işler?",
    # 40
    "Radyoloji merkez sorumlusunun personel eğitimi, cihaz testleri ve doz sınırının aşılması konusundaki görevleri nelerdir?",
    # 41
    "Türkiye'de tedavi talep eden yabancı hastaların giderleri hangi koşullarla ve en fazla kaç hasta için karşılanır?",
    # 42
    "Organ nakli merkezleri ile radyoloji merkezlerinin kalite yönetim sistemi kurma yükümlülükleri nelerdir?",
    # 43
    "Hangi hastaneler organ kaynağı merkezi kabul edilir? Yoğun bakım yatak sayısına göre kaç organ ve doku nakli koordinatörü görevlendirilir ve bu koordinatörün görevleri nelerdir?",
    # 44
    "Radyoloji merkezlerinde çalışan personel hangi dozimetreleri kullanmalıdır? Hamile veya emziren personelin çalışma koşulları nasıl düzenlenir?",
    # 45
    "Sağlık meslek mensuplarının tıbbi işlemleri nedeniyle soruşturma izni kim tarafından verilir? Mesleki Sorumluluk Kurulu kimlerden oluşur ve nasıl karar alır?",
    # 46
    "Organ nakli merkezlerinde verici verileri ile radyoloji merkezlerinde kalite, radyasyon kaynağı ve personel doz kayıtları en az ne kadar süre saklanır?",
    # 47
    "Organ nakli merkezlerinin bir takvim yılı içinde yapması gereken asgari nakil sayıları nelerdir ve bu sayıları tamamlamayan merkezlere ne olur?",
    # 48
    "NDK lisansının askıya alınması veya iptali ile zorunlu personelin görevden ayrılması durumunda radyoloji merkezinin faaliyeti ne kadar süreyle durdurulur?",
    # 49
    "Sahte tıbbi cihazı piyasaya arz etmenin ve izin verilen yerler dışında tıbbi cihaz satışı yapmanın cezası nedir ve bu cezaları kim uygular?",
    # 50
    "Organ nakli ve radyoloji hizmetleri yönetmelikleri hangi kanunlara ve 3359 sayılı Kanunun hangi maddelerine dayanılarak hazırlanmıştır?",
    # 51
    "Böbrek ve karaciğer nakli merkezlerinde hasta ve greft yaşam süresi hangi oranların altına düşerse merkez uyarılır veya faaliyet izni iptal edilir?",
    # 52
    "Radyoloji merkez sorumlusunun izinli veya hasta olması halinde uzaktan raporlama yapabilmesinin sınırları nelerdir ve vekalet edecek uzman yoksa ne yapılır?",
    # 53
    "Sağlık Bakanlığına bağlı kuruluşlarda çalışan tabip, uzman tabip ve aile hekimleri hangi yaşa kadar çalışabilir?",
    # 54
    "Organ nakli yönetmeliği, radyoloji yönetmeliği ve Sağlık Hizmetleri Temel Kanunu ne zaman yürürlüğe girer ve hükümlerini kim yürütür?",
    # 55
    "SGK ile sözleşmeli organ nakli merkezleri hastalardan ilave ücret alabilir mi? Nakil sonrası hasta takibi ne kadar sürer ve maddi çıkar sağlayan merkeze ne olur?",
    # 56
    "Özel radyoloji merkezlerinin isimlendirilmesi ve tabelalarında 'özel' ibaresinin kullanımı ile ilgili kurallar nelerdir?",
    # 57
    "Yurt dışında görev yapan veya eğitimini yurt dışında tamamlayan tabip ve akademisyenler hangi şartlarla Devlet hizmeti yükümlülüğünden muaf tutulur?",
    # 58
    "Radyoloji çekim kalitesi değerlendirmesinde hangi form kullanılır ve kritik kalite ihlali sayılan sonuçlarda ne yapılır?",
    # 59
    "Sağlık uygulama ve araştırma merkezi bulunmayan vakıf üniversiteleri özel hastanelerle nasıl işbirliği yapabilir?",
    # 60
    "Radyolojik görüntüleme ve raporlama hizmet alımında raporların imzalanması ve uzmanlık eğitimi veren kuruluşlar için hizmet alım oranı sınırı nasıl düzenlenmiştir?",
]

test_y = [
    # 1
    ("44d588f4-9687-4c64-a0f4-dedf11608bb7", "091abdbd-4875-4738-9bfb-fbac25ea4c2b", "1cbe936e-474f-4312-9092-444aeb40fad5"),
    # 2
    ("db4eb183-1dd8-4dd9-893d-c5044d5eb09b",),
    # 3
    ("02b81b26-52d3-427a-82df-9037ebc538bf",),
    # 4
    ("086f6b9e-1de0-45af-ba3d-536596c4e928",),
    # 5
    ("db4eb183-1dd8-4dd9-893d-c5044d5eb09b",),
    # 6
    ("8a5e506e-8e07-4e38-8d68-f211139ba5b6",),
    # 7
    ("5df1d42a-77f6-4380-af92-681e46067f9c", "e0aaf7ca-2c17-4a49-b921-f73836fe935f", "9d5cb19f-97e4-47c7-ac83-d0a32a48a774"),
    # 8
    ("0c451d46-d225-48f6-8c9e-cde64d31ad2e",),
    # 9
    ("1856dac7-842a-465b-bd5f-1a3abf33a0ea",),
    # 10
    ("49198c14-a958-4c3b-ad6f-3c3f6d18c4c4",),
    # 11
    ("edc8b4b3-131b-4fb5-91ba-232e22f8ffcd",),
    # 12
    ("99c38796-8670-4fe7-84cf-a61b39018b9f", "182e4fba-5986-4299-aa11-733054725ad3", "e6281e51-f45c-4312-8855-a5eb7f331254", "873a3582-0ab6-4dda-a6df-56bb4aa41cfa"),
    # 13
    ("e50671d6-9456-400e-9013-22f40f3f7a80",),
    # 14
    ("a8e67f6a-9a6f-43cf-bea2-be8f05effff9",),
    # 15
    ("8e8ede7b-c566-4226-86dd-219722071ab4",),
    # 16
    ("553f03cb-fd07-4807-9c51-f1d5bb76e224",),
    # 17
    ("08b001d6-fc3c-4542-bb11-2b20912a7d4a",),
    # 18
    ("99c38796-8670-4fe7-84cf-a61b39018b9f", "88dc4803-d294-42c1-8fce-dcc8861b7a1d", "873a3582-0ab6-4dda-a6df-56bb4aa41cfa"),
    # 19
    ("cb87d5d5-5041-41aa-849a-7afc5a53b50d",),
    # 20
    ("6efbb165-4cb6-47a9-a25a-76ee082cf068", "810c1c8b-dd5e-4904-ac62-50cd69497e02"),
    # 21
    ("a6bb8316-3cb3-4231-baf6-dd98be8a5c59",),
    # 22
    ("51745ff6-982b-4d85-aab6-5b958fc1ed98",),
    # 23
    ("9a6ac2dd-7186-4397-b705-44b3c131eaca", "f9563752-67ae-4fe6-93cf-99dc04045c04", "ddde3930-e35e-4959-ad9f-a0f1a1693b07"),
    # 24
    ("103d966b-6ede-46c4-9a7f-f065ea2fa8da",),
    # 25
    ("cb5546d5-1e30-4381-8ee8-03e1738a6690", "a4940bbd-3176-457a-975d-334788995612"),
    # 26
    ("73e5e237-7b0e-428d-a9db-4c78e30fe28b", "64fcb5e2-fef1-4eb2-bad3-1050477664fa"),
    # 27
    ("ad8802a2-5bb9-4a1b-ba9b-b0388bec02a7",),
    # 28
    ("a4940bbd-3176-457a-975d-334788995612",),
    # 29
    ("ac5c7ded-e2f9-4893-8d37-fed3402e9e12", "dc03fea0-a5e0-4cad-85e7-ad191a42f3ab", "873a3582-0ab6-4dda-a6df-56bb4aa41cfa"),
    # 30
    ("4f4f094a-a7f9-46d7-ae13-df27b423b2c3",),
    # 31
    ("14d8cab6-3eb0-4caa-a8c9-8ada27e76fc5",),
    # 32
    ("37b46bd4-d385-47cb-b34e-5fe5aa5e9ce2",),
    # 33
    ("ad8802a2-5bb9-4a1b-ba9b-b0388bec02a7", "49198c14-a958-4c3b-ad6f-3c3f6d18c4c4", "f5185b90-1525-4473-a74f-9d9c542da907"),
    # 34
    ("776e6f25-1c8a-4afc-a880-72be38a20148",),
    # 35
    ("5d0e1b0a-35f4-42ba-ba4e-449e589a3071",),
    # 36
    ("4c770c87-8341-4bc9-9e9d-de73dd92351c", "2b9e7c85-2c86-4fe3-9845-31dccbe26893"),
    # 37
    ("873a3582-0ab6-4dda-a6df-56bb4aa41cfa", "2adf753e-6bd8-40b0-a5aa-f3a6d1ba909d"),
    # 38
    ("182e4fba-5986-4299-aa11-733054725ad3", "873a3582-0ab6-4dda-a6df-56bb4aa41cfa"),
    # 39
    ("6627e05f-343f-4d50-8f09-9be060d809b3",),
    # 40
    ("2b9e7c85-2c86-4fe3-9845-31dccbe26893", "2a260abf-f027-46ff-acd1-12ab1e63d70f"),
    # 41
    ("d2ea86bc-5c46-4fe0-86da-6dacb6cc89ac",),
    # 42
    ("091bb717-f310-4b43-95f0-fcb613deba28", "5d25828d-be51-4f6c-9970-886ceebabd94"),
    # 43
    ("52a9025f-d7da-45e0-8e9a-5d85c39f655b",),
    # 44
    ("e2999fa2-dfd9-468f-84d5-d87705ff792e", "ac03eb57-d45c-448c-910a-bb390a397505"),
    # 45
    ("2ca7c17d-7127-4e2d-ac03-48d33f7148ee",),
    # 46
    ("9a6ac2dd-7186-4397-b705-44b3c131eaca", "f9563752-67ae-4fe6-93cf-99dc04045c04"),
    # 47
    ("7ed1d03e-4f8d-4a09-948e-01c830a2235f", "182e4fba-5986-4299-aa11-733054725ad3"),
    # 48
    ("dba9e3d1-02a7-4b93-a364-77cd28a4f4d8", "e6281e51-f45c-4312-8855-a5eb7f331254"),
    # 49
    ("03fc81b0-9bd3-4d1d-be01-2c1d623ffa69",),
    # 50
    ("76cff4fc-a9d7-441f-b8dc-00b85695849e", "e0aaf7ca-2c17-4a49-b921-f73836fe935f"),
    # 51
    ("182e4fba-5986-4299-aa11-733054725ad3",),
    # 52
    ("e6281e51-f45c-4312-8855-a5eb7f331254",),
    # 53
    ("1e17af81-a1d2-4459-8e93-8cb4a47cfd41",),
    # 54
    ("34d42b40-c425-49a3-a533-0bcf3eac90b6", "33fe0400-b579-408a-9dc9-da59fa927734", "54ef9d7b-6f8a-46d4-a133-edd3edd2ae89", "a33ec8bb-12e9-4fd7-bd53-4b6f0f9a817f"),
    # 55
    ("99c38796-8670-4fe7-84cf-a61b39018b9f",),
    # 56
    ("88dc4803-d294-42c1-8fce-dcc8861b7a1d",),
    # 57
    ("8eae41cd-a55a-4240-b256-b7c8978f7c4c", "175a78e9-1ed3-4c8b-becc-00b58b7cdd3d", "fb44a9f0-055e-4cd7-b467-e30afe10aac3"),
    # 58
    ("5d25828d-be51-4f6c-9970-886ceebabd94",),
    # 59
    ("c7138290-6e1c-402c-a38d-bc08b56715fa",),
    # 60
    ("ea1c1059-bd7a-47cb-9b2e-a74840ea68fe",),
]
