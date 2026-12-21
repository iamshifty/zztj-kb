# -*- coding: utf-8 -*-
"""《资治通鉴》企业管理知识库 · 混合检索与问答引擎

链路：查询归一 → bigram词法召回 + LSA语义召回 → RRF融合 → 溯源输出
原则（严格遵循方案）：史实可溯源、解读不杜撰、无据拒答。
零依赖：标准库 + numpy。数据全内存加载，线程安全。
"""
import os, re, json, sqlite3, math
from collections import Counter
import numpy as np

BASE = os.environ.get("ZZTJ_KB_HOME", os.path.dirname(os.path.abspath(__file__)))
DB = BASE + "/zztj_kb.db"
VEC = BASE + "/vectors.npz"

# RRF 融合权重（承接 294 卷 / 3M 字规模调优）：
#   fused = W_BM25 * Σ_bm25 1/(k+rank) + W_LSA * Σ_lsa 1/(k+rank)
# 语料扩到 3M 后，LSA 语义层把异卷/异代噪声顶进前 20，在 rank≈16–26 与 BM25 强证据竞争，
# 1:1 融合在 top-1/top-3 上精度回退（实测 RRF@3 84% < BM25-only 84%、@1 63% < 74%）。
# 故向 BM25 加权 2:1，并对 BM25 前 PROTECT_HEAD 名做受保护头部（LSA 噪声永不反超），
# LSA 仅在头部之后作为召回扩展贡献；阈值（0.008 门禁）保持不变。
W_BM25 = 2.0
W_LSA = 1.0
PROTECT_HEAD = 3

# 古今词映射（承接方案 §查询改写：古今词映射 + 别名归一）
ALIAS = {
    "曹操": ["曹孟德", "魏武帝"], "唐太宗": ["李世民"], "刘邦": ["汉高祖", "沛公"],
    "授权": ["无为", "委任", "付托"], "纳谏": ["谏言", "进谏", "直言"], "用人": ["任人", "知人", "举贤"],
    "改革": ["变法", "改制", "更化"], "危机": ["败亡", "祸乱", "倾危"],
    # 企业治理常用词映射到史籍词
    "控股": ["擅权", "专政", "独断"], "董事": ["公卿", "尚书", "大臣"],
    "股权": ["封地", "采邑", "食邑"], "合伙": ["合纵", "连横", "同盟"],
    "分红": ["分封", "赐予", "赏赐"], "出资": ["供给", "资助", "输财"],
    "退出": ["致仕", "解甲", "归田", "乞骸"], "架空": ["隔绝", "疏远", "夺权"],
    "内耗": ["党争", "朋党", "倾轧"], "派系": ["朋党", "党羽", "私党"],
    "元老": ["宿将", "老臣", "元勋"], "骨干": ["心腹", "爪牙", "干将"],
    "甲方": ["主上", "君主", "上位"], "乙方": ["臣下", "属官", "下位"],
    "挂靠": ["借名", "假借", "依附"], "代持": ["代管", "托付", "寄托"],
    "印章": ["符节", "印绶", "虎符"], "财务": ["钱谷", "府库", "度支"],
    "人事": ["选举", "铨叙", "除授"], "决策": ["决断", "裁决", "定策"],
    "执行": ["承制", "奉行", "布置"], "监督": ["监察", "纠察", "举劾"],
    "审计": ["计会", "覆核", "按比"], "风控": ["防微", "杜渐", "备豫"],
    "合规": ["守法", "奉令", "循制"], "对赌": ["立誓", "约誓", "盟约"],
}
REV = {a: k for k, vs in ALIAS.items() for a in vs}

# ── 繁简归一（离线 opencc t2s 生成，CJK 基本区 3553 组繁→简；构建期一次性，运行期零依赖）──
TS_K = "丟並乾亂亙亞佇佈佔併來侖侶侷俁係俓俔俠俥俬倀倆倈倉個們倖倫倲偉偑側偵偽傌傑傖傘備傢傭傯傳傴債傷傾僂僅僉僑僕僞僤僥僨僱價儀儁儂億儈儉儎儐儔儕儘償儣優儭儲儷儸儺儻儼兇兌兒兗內兩冊冑冪凈凍凙凜凱別刪剄則剋剎剗剛剝剮剴創剷剾劃劇劉劊劌劍劏劑劚勁勑動務勛勝勞勢勣勩勱勳勵勸勻匭匯匱區協卹卻卽厙厠厤厭厲厴參叄叢吒吳吶呂咼員哯唄唓唸問啓啞啟啢喎喚喪喫喬單喲嗆嗇嗊嗎嗚嗩嗰嗶嗹嘆嘍嘓嘔嘖嘗嘜嘩嘪嘮嘯嘰嘳嘵嘸嘺嘽噁噅噓噚噝噞噠噥噦噯噲噴噸噹嚀嚇嚌嚐嚕嚙嚛嚥嚦嚧嚨嚮嚲嚳嚴嚶嚽囀囁囂囃囅囈囉囌囑囒囪圇國圍園圓圖團圞垻埡埨埬埰執堅堊堖堚堝堯報場塊塋塏塒塗塚塢塤塵塸塹塿墊墜墠墮墰墲墳墶墻墾壇壈壋壎壓壗壘壙壚壜壞壟壠壢壣壩壪壯壺壼壽夠夢夥夾奐奧奩奪奬奮奼妝姍姦娙娛婁婡婦婭媈媧媯媰媼媽嫋嫗嫵嫺嫻嫿嬀嬃嬇嬈嬋嬌嬙嬡嬣嬤嬦嬪嬰嬸嬻孃孄孆孇孋孌孎孫學孻孾孿宮寀寠寢實寧審寫寬寵寶將專尋對導尷屆屍屓屜屢層屨屩屬岡峯峴島峽崍崑崗崙崢崬嵐嵗嵼嵽嵾嶁嶄嶇嶈嶔嶗嶘嶠嶢嶧嶨嶮嶸嶹嶺嶼嶽巊巋巒巔巖巗巘巰巹帥師帳帶幀幃幓幗幘幝幟幣幩幫幬幹幾庫廁廂廄廈廎廕廚廝廞廟廠廡廢廣廧廩廬廳弒弔弳張強彃彄彆彈彌彎彔彙彠彥彫彲彿後徑從徠復徵徹徿恆恥悅悞悵悶悽惡惱惲惻愛愜愨愴愷愻愾慄態慍慘慚慟慣慤慪慫慮慳慶慺慼慾憂憊憐憑憒憖憚憢憤憫憮憲憶憸憹懀懇應懌懍懎懞懟懣懤懨懲懶懷懸懺懼懾戀戇戔戧戩戰戱戲戶拋挩挱挾捨捫捱捲掃掄掆掗掙掚掛採揀揚換揮揯損搖搗搵搶摋摐摑摜摟摯摳摶摺摻撈撊撏撐撓撝撟撣撥撧撫撲撳撻撾撿擁擄擇擊擋擓擔據擟擠擣擫擬擯擰擱擲擴擷擺擻擼擽擾攄攆攋攏攔攖攙攛攜攝攢攣攤攪攬敎敓敗敘敵數斂斃斅斆斕斬斷斸於旂旣昇時晉晛晝暈暉暐暘暢暫曄曆曇曉曊曏曖曠曥曨曬書會朥朧朮東枴柵柺査桱桿梔梖梘梜條梟梲棄棊棖棗棟棡棧棲棶椏椲楇楊楓楨業極榘榦榪榮榲榿構槍槓槤槧槨槫槮槳槶槼樁樂樅樑樓標樞樠樢樣樤樧樫樳樸樹樺樿橈橋機橢橫橯檁檉檔檜檟檢檣檭檮檯檳檵檸檻櫃櫅櫍櫓櫚櫛櫝櫞櫟櫠櫥櫧櫨櫪櫫櫬櫱櫳櫸櫻欄欅欇權欍欏欐欑欒欓欖欘欞欽歎歐歟歡歲歷歸歿殘殞殢殤殨殫殭殮殯殰殲殺殻殼毀毆毊毿氂氈氌氣氫氬氭氳氾汎汙決沒沖況泝洩洶浹浿涇涗涼淒淚淥淨淩淪淵淶淺渙減渢渦測渾湊湋湞湧湯溈準溝溡溫溮溳溼滄滅滌滎滙滬滯滲滷滸滻滾滿漁漊漍漚漢漣漬漲漵漸漿潁潑潔潕潙潚潛潣潤潯潰潷潿澀澅澆澇澐澗澠澤澦澩澫澬澮澱澾濁濃濄濆濕濘濚濛濜濟濤濧濫濰濱濺濼濾濿瀂瀃瀅瀆瀇瀉瀋瀏瀕瀘瀝瀟瀠瀦瀧瀨瀰瀲瀾灃灄灍灑灒灕灘灙灝灡灣灤灧灩災為烏烴無煇煉煒煙煢煥煩煬煱熂熅熉熌熒熓熗熚熡熰熱熲熾燀燁燈燉燒燖燙燜營燦燬燭燴燶燻燼燾爃爄爇爍爐爖爛爥爧爭爲爺爾牀牆牘牽犖犛犞犢犧狀狹狽猌猙猶猻獁獃獄獅獊獎獨獩獪獫獮獰獱獲獵獷獸獺獻獼玀玁珼現琱琺琿瑋瑒瑣瑤瑩瑪瑲瑻瑽璉璊璕璗璝璡璣璦璫璯環璵璸璼璽璾璿瓄瓅瓊瓏瓔瓕瓚瓛甌甕產産甦甯畝畢畫異畵當畼疇疊痙痠痮痾瘂瘋瘍瘓瘞瘡瘧瘮瘱瘲瘺瘻療癆癇癉癐癒癘癟癡癢癤癥癧癩癬癭癮癰癱癲發皁皚皟皰皸皺盃盜盞盡監盤盧盨盪眝眞眥眾睍睏睜睞瞘瞜瞞瞤瞶瞼矇矉矑矓矚矯硃硜硤硨硯碕碙碩碭碸確碼碽磑磚磠磣磧磯磽磾礄礆礎礐礒礙礦礪礫礬礮礱祕祿禍禎禕禡禦禪禮禰禱禿秈稅稈稏稜稟種稱穀穇穌積穎穠穡穢穩穫穭窩窪窮窯窵窶窺竄竅竇竈竊竚竪竱競筆筍筧筴箇箋箏節範築篋篔篘篠篢篤篩篳篸簀簂簍簑簞簡簢簣簫簹簽簾籃籅籋籌籔籙籛籜籟籠籤籩籪籬籮籲粵糉糝糞糧糰糲糴糶糹糺糾紀紂紃約紅紆紇紈紉紋納紐紓純紕紖紗紘紙級紛紜紝紞紟紡紬紮細紱紲紳紵紹紺紼紿絀絁終絃組絅絆絍絎結絕絙絛絝絞絡絢絥給絧絨絪絰統絲絳絶絹絺綀綁綃綄綆綇綈綉綋綌綎綏綐綑經綖綜綝綞綟綠綡綢綣綧綪綫綬維綯綰綱網綳綴綵綸綹綺綻綽綾綿緄緇緊緋緍緑緒緓緔緗緘緙線緝緞緟締緡緣緤緦編緩緬緮緯緰緱緲練緶緷緸緹緻緼縈縉縊縋縍縎縐縑縕縗縛縝縞縟縣縧縫縬縭縮縯縰縱縲縳縴縵縶縷縸縹縺總績繂繃繅繆繈繏繐繒繓織繕繚繞繟繡繢繨繩繪繫繬繭繮繯繰繳繶繷繸繹繻繼繽繾繿纁纆纇纈纊續纍纏纓纔纕纖纗纘纚纜缽罃罈罌罎罰罵罷羅羆羈羋羣羥羨義羵羶習翫翬翹翽耬耮聖聞聯聰聲聳聵聶職聹聻聽聾肅脅脈脛脣脥脩脫脹腎腖腡腦腪腫腳腸膃膕膚膞膠膢膩膹膽膾膿臉臍臏臗臘臚臟臠臢臥臨臺與興舉舊舘艙艣艤艦艫艱艷芻苧茲荊莊莖莢莧菕華菴菸萇萊萬萴萵葉葒葝葤葦葯葷蒍蒐蒓蒔蒕蒞蒭蒼蓀蓆蓋蓧蓮蓯蓴蓽蔄蔔蔘蔞蔣蔥蔦蔭蔯蔿蕁蕆蕎蕒蕓蕕蕘蕝蕢蕩蕪蕭蕳蕷蕽薀薆薈薊薌薑薔薘薟薦薩薳薴薵薹薺藍藎藝藥藪藭藴藶藷藹藺蘀蘄蘆蘇蘊蘋蘚蘞蘟蘢蘭蘺蘿虆虉處虛虜號虧虯蛺蛻蜆蝀蝕蝟蝦蝨蝸螄螞螢螮螻螿蟂蟄蟈蟎蟘蟜蟣蟬蟯蟲蟳蟶蟻蠀蠁蠅蠆蠍蠐蠑蠔蠙蠟蠣蠦蠨蠱蠶蠻蠾衆衊術衕衚衛衝袞裊裏補裝裡製複褌褘褲褳褸褻襀襇襉襏襓襖襗襘襝襠襤襪襬襯襰襲襴襵覈見覎規覓視覘覛覡覥覦親覬覯覲覷覹覺覼覽覿觀觴觶觸訁訂訃計訊訌討訏訐訑訒訓訕訖託記訛訜訝訞訟訢訣訥訨訩訪設許訴訶診註証詀詁詆詊詎詐詑詒詓詔評詖詗詘詛詝詞詠詡詢詣試詩詪詫詬詭詮詰話該詳詵詷詼詿誂誄誅誆誇誋誌認誑誒誕誘誚語誠誡誣誤誥誦誨說誫説誰課誳誴誶誷誹誺誼誾調諂諄談諉請諍諏諑諒諓論諗諛諜諝諞諟諡諢諣諤諥諦諧諫諭諮諯諰諱諲諳諴諶諷諸諺諼諾謀謁謂謄謅謆謉謊謎謏謐謔謖謗謙謚講謝謠謡謨謫謬謭謯謱謳謸謹謾譁譂譅譆證譊譎譏譑譓譖識譙譚譜譞譟譨譫譭譯議譴護譸譽譾讀讅變讋讌讎讒讓讕讖讚讜讞豈豎豐豔豬豵豶貓貗貙貝貞貟負財貢貧貨販貪貫責貯貰貲貳貴貶買貸貺費貼貽貿賀賁賂賃賄賅資賈賊賑賒賓賕賙賚賜賝賞賟賠賡賢賣賤賦賧質賫賬賭賰賴賵賺賻購賽賾贃贄贅贇贈贉贊贋贍贏贐贑贓贔贖贗贚贛贜赬趕趙趨趲跡踐踰踴蹌蹔蹕蹟蹠蹣蹤蹳蹺蹻躂躉躊躋躍躎躑躒躓躕躘躚躝躡躥躦躪軀軉車軋軌軍軏軑軒軔軕軗軛軜軝軟軤軨軫軬軲軷軸軹軺軻軼軾軿較輄輅輇輈載輊輋輒輓輔輕輖輗輛輜輝輞輟輢輥輦輨輩輪輬輮輯輳輶輷輸輻輼輾輿轀轂轄轅轆轇轉轊轍轎轐轔轗轟轠轡轢轣轤辦辭辮辯農迴逕這連週進遊運過達違遙遜遞遠遡適遱遲遷選遺遼邁還邇邊邏邐郟郵鄆鄉鄒鄔鄖鄟鄧鄩鄭鄰鄲鄳鄴鄶鄺酇酈醃醖醜醞醟醣醫醬醱醲醶釀釁釃釅釋釐釒釓釔釕釗釘釙釚針釟釣釤釦釧釨釩釲釳釴釵釷釹釺釾釿鈀鈁鈃鈄鈅鈆鈇鈈鈉鈋鈍鈎鈐鈑鈒鈔鈕鈖鈗鈛鈞鈠鈡鈣鈥鈦鈧鈮鈯鈰鈲鈳鈴鈷鈸鈹鈺鈽鈾鈿鉀鉁鉅鉆鉈鉉鉊鉋鉍鉑鉔鉕鉗鉚鉛鉝鉞鉠鉢鉤鉥鉦鉧鉬鉭鉮鉳鉶鉷鉸鉺鉻鉽鉾鉿銀銁銂銃銅銈銊銍銏銑銓銖銘銚銛銜銠銣銥銦銨銩銪銫銬銱銳銶銷銹銻銼鋁鋂鋃鋅鋇鋉鋌鋏鋐鋒鋗鋙鋝鋟鋠鋣鋤鋥鋦鋨鋩鋪鋭鋮鋯鋰鋱鋶鋸鋹鋼錀錁錂錄錆錇錈錏錐錒錕錘錙錚錛錜錝錞錟錠錡錢錤錥錦錨錩錫錮錯録錳錶錸錼錽鍀鍁鍃鍄鍅鍆鍇鍈鍉鍊鍋鍍鍒鍔鍘鍚鍛鍠鍤鍥鍩鍬鍭鍮鍰鍵鍶鍺鍼鍾鎂鎄鎇鎈鎊鎌鎍鎓鎔鎖鎘鎙鎚鎛鎝鎞鎡鎢鎣鎦鎧鎩鎪鎬鎭鎮鎯鎰鎲鎳鎵鎶鎷鎸鎿鏃鏆鏇鏈鏉鏌鏍鏏鏐鏑鏗鏘鏚鏜鏝鏞鏟鏡鏢鏤鏥鏦鏨鏰鏵鏷鏹鏺鏻鏽鏾鐃鐄鐇鐈鐋鐍鐎鐏鐐鐒鐓鐔鐘鐙鐝鐠鐥鐦鐧鐨鐩鐪鐫鐮鐯鐲鐳鐵鐶鐸鐺鐼鐽鐿鑀鑄鑉鑊鑌鑑鑒鑔鑕鑞鑠鑣鑥鑪鑭鑰鑱鑲鑴鑷鑹鑼鑽鑾鑿钁钂長門閂閃閆閈閉開閌閍閎閏閐閑閒間閔閗閘閝閞閡閣閤閥閨閩閫閬閭閱閲閵閶閹閻閼閽閾閿闃闆闇闈闉闊闋闌闍闐闑闒闓闔闕闖關闞闠闡闢闤闥陘陝陞陣陰陳陸陽隉隊階隑隕際隤隨險隮隯隱隴隸隻雋雖雙雛雜雞離難雲電霑霢霣霧霼霽靂靄靆靈靉靚靜靝靦靧靨鞏鞝鞦鞽鞾韁韃韆韉韋韌韍韓韙韚韛韜韝韞韠韻響頁頂頃項順頇須頊頌頍頎頏預頑頒頓頔頗領頜頠頡頤頦頫頭頮頰頲頴頵頷頸頹頻頽顂顃顅顆題額顎顏顒顓顔顗願顙顛類顢顣顥顧顫顬顯顰顱顳顴風颭颮颯颰颱颳颶颷颸颺颻颼颾飀飄飆飈飋飛飠飢飣飥飦飩飪飫飭飯飱飲飴飵飶飼飽飾飿餃餄餅餈餉養餌餎餏餑餒餓餔餕餖餗餘餚餛餜餞餡餦餧館餪餫餬餭餱餳餵餶餷餸餺餼餾餿饁饃饅饈饉饊饋饌饑饒饗饘饜饞饟饠饢馬馭馮馯馱馳馴馹馼駁駃駉駊駎駐駑駒駓駔駕駘駙駚駛駝駞駟駡駢駤駧駩駪駫駭駰駱駶駸駻駼駿騁騂騃騄騅騉騊騌騍騎騏騑騔騖騙騚騜騝騞騟騠騤騧騪騫騭騮騰騱騴騵騶騷騸騻騼騾驀驁驂驃驄驅驊驋驌驍驎驏驓驕驗驙驚驛驟驢驤驥驦驨驪驫骯髏髒體髕髖髮鬆鬍鬖鬚鬠鬢鬥鬧鬨鬩鬮鬱鬹魎魘魚魛魟魢魥魦魨魯魴魵魷魺魽鮀鮁鮃鮄鮅鮆鮈鮊鮋鮍鮎鮐鮑鮒鮓鮚鮜鮝鮞鮟鮠鮡鮣鮤鮦鮪鮫鮭鮮鮯鮰鮳鮵鮶鮸鮺鮿鯀鯁鯄鯆鯇鯉鯊鯒鯔鯕鯖鯗鯛鯝鯞鯡鯢鯤鯧鯨鯪鯫鯬鯰鯱鯴鯶鯷鯻鯽鯾鯿鰁鰂鰃鰆鰈鰉鰊鰋鰌鰍鰏鰐鰑鰒鰓鰕鰛鰜鰟鰠鰣鰤鰥鰦鰧鰨鰩鰫鰭鰮鰱鰲鰳鰵鰶鰷鰹鰺鰻鰼鰽鰾鱀鱂鱄鱅鱆鱇鱈鱉鱊鱒鱔鱖鱗鱘鱚鱝鱟鱠鱢鱣鱤鱧鱨鱭鱮鱯鱲鱷鱸鱺鳥鳧鳩鳬鳲鳳鳴鳶鳷鳼鳽鳾鴀鴃鴅鴆鴇鴉鴐鴒鴔鴕鴗鴛鴜鴝鴞鴟鴣鴥鴦鴨鴮鴯鴰鴲鴳鴴鴷鴻鴽鴿鵁鵂鵃鵊鵏鵐鵑鵒鵓鵚鵜鵝鵟鵠鵡鵧鵩鵪鵫鵬鵮鵯鵰鵲鵷鵾鶄鶇鶉鶊鶌鶒鶓鶖鶗鶘鶚鶠鶡鶥鶦鶩鶪鶬鶭鶯鶰鶱鶲鶴鶹鶺鶻鶼鶿鷀鷁鷂鷄鷅鷉鷊鷐鷓鷔鷖鷗鷙鷚鷟鷣鷤鷥鷦鷨鷩鷫鷭鷯鷲鷳鷴鷷鷸鷹鷺鷽鷿鸂鸇鸊鸋鸌鸏鸑鸕鸗鸘鸚鸛鸝鸞鹵鹹鹺鹼鹽麗麥麨麩麪麫麬麯麲麳麴麵麷麼麽黃黌點黨黲黴黶黷黽黿鼂鼉鼕鼴齊齋齎齏齒齔齕齗齘齙齜齟齠齡齣齦齧齩齪齬齭齮齯齰齲齴齶齷齼齾龍龎龐龑龓龔龕龜龭龯鿁鿓"
TS_V = "丢并干乱亘亚伫布占并来仑侣局俣系𠇹伣侠伡私伥俩俫仓个们幸伦㑈伟㐽侧侦伪㐷杰伧伞备家佣偬传伛债伤倾偻仅佥侨仆伪𫢸侥偾雇价仪俊侬亿侩俭傤傧俦侪尽偿𠆲优𠋆储俪㑩傩傥俨凶兑儿兖内两册胄幂净冻𪞝凛凯别删刭则克刹刬刚剥剐剀创铲𠛅划剧刘刽刿剑㓥剂㔉劲𠡠动务勋胜劳势𪟝勚劢勋励劝匀匦汇匮区协恤却即厍厕历厌厉厣参叁丛咤吴呐吕呙员𠯟呗𪠳念问启哑启唡㖞唤丧吃乔单哟呛啬唝吗呜唢𠮶哔𪡏叹喽啯呕啧尝唛哗𪡃唠啸叽𪡞哓呒𪡀啴恶𠯠嘘㖊咝𪡋哒哝哕嗳哙喷吨当咛吓哜尝噜啮𪠸咽呖𠰷咙向亸喾严嘤𪢕啭嗫嚣𠱞冁呓啰苏嘱𪢠囱囵国围园圆图团𪢮坝垭𫭢𪣆采执坚垩垴𪣒埚尧报场块茔垲埘涂冢坞埙尘𫭟堑𪣻垫坠𫮃堕坛𪢸坟垯墙垦坛𡒄垱埙压𡋤垒圹垆坛坏垄垅坜𪤚坝塆壮壶壸寿够梦伙夹奂奥奁夺奖奋姹妆姗奸𫰛娱娄𫝫妇娅𫝨娲妫㛀媪妈袅妪妩娴娴婳妫媭𫝬娆婵娇嫱嫒𪥰嬷𫝩嫔婴婶𪥿娘𫝮𫝭𪥫㛤娈𡠟孙学𡥧𪧀孪宫采𪧘寝实宁审写宽宠宝将专寻对导尴届尸屃屉屡层屦𪨗属冈峰岘岛峡崃昆岗仑峥岽岚岁𡶴𫶇㟥嵝崭岖𡺃嵚崂𡺄峤峣峄峃崄嵘𫝵岭屿岳𪩎岿峦巅岩𪨷𪩘巯卺帅师帐带帧帏㡎帼帻𪩷帜币𪩸帮帱干几库厕厢厩厦庼荫厨厮𫷷庙厂庑废广𪪞廪庐厅弑吊弪张强𪪼𫸩别弹弥弯录汇彟彦雕彨佛后径从徕复征彻𪫌恒耻悦悮怅闷凄恶恼恽恻爱惬悫怆恺𢙏忾栗态愠惨惭恸惯悫怄怂虑悭庆㥪戚欲忧惫怜凭愦慭惮𢙒愤悯怃宪忆𪫺𢙐𢙓恳应怿懔𢠁蒙怼懑㤽恹惩懒怀悬忏惧慑恋戆戋戗戬战戯戏户抛捝挲挟舍扪挨卷扫抡㧏挜挣𪭵挂采拣扬换挥搄损摇捣揾抢𢫬𪭢掴掼搂挚抠抟折掺捞𪭾挦撑挠㧑挢掸拨𪮖抚扑揿挞挝捡拥掳择击挡㧟担据𪭧挤捣𢬍拟摈拧搁掷扩撷摆擞撸㧰扰摅撵𪮶拢拦撄搀撺携摄攒挛摊搅揽教敚败叙敌数敛毙𢽾敩斓斩断𣃁于旗既升时晋𬀪昼晕晖𬀩旸畅暂晔历昙晓𪰶向暧旷𣆐昽晒书会𦛨胧术东拐栅拐查𣐕杆栀𪱷枧𬂩条枭棁弃棋枨枣栋㭎栈栖梾桠㭏𣒌杨枫桢业极矩干杩荣榅桤构枪杠梿椠椁𣏢椮桨椢椝桩乐枞梁楼标枢𣗊㭤样𣔌榝㭴桪朴树桦椫桡桥机椭横𣓿檩柽档桧槚检樯𣘴梼台槟𪲛柠槛柜𪲎𬃊橹榈栉椟橼栎𪲮橱槠栌枥橥榇蘖栊榉樱栏榉𪳍权𣐤椤𪲔𪴙栾𣗋榄𣚚棂钦叹欧欤欢岁历归殁残殒𣨼殇㱮殚僵殓殡㱩歼杀壳壳毁殴𪵑毵牦毡氇气氢氩𣱝氲泛泛污决没冲况溯泄汹浃𬇙泾涚凉凄泪渌净凌沦渊涞浅涣减沨涡测浑凑𣲗浈涌汤沩准沟𪶄温浉涢湿沧灭涤荥汇沪滞渗卤浒浐滚满渔溇𬇹沤汉涟渍涨溆渐浆颍泼洁𣲘沩㴋潜𫞗润浔溃滗涠涩𣶩浇涝沄涧渑泽滪泶𬇕𫞚浍淀㳠浊浓㳡𣸣湿泞溁蒙浕济涛㳔滥潍滨溅泺滤𪵱澛𣽷滢渎㲿泻沈浏濒泸沥潇潆潴泷濑弥潋澜沣滠𫞝洒𪷽漓滩𣺼灏㳕湾滦滟滟灾为乌烃无𪸩炼炜烟茕焕烦炀㶽𪸕煴𤈶𤇄荧𤆡炝𤇹𤋏𬉼热颎炽𬊤烨灯炖烧𬊈烫焖营灿毁烛烩㶶熏烬焘𫞡𤇃𦶟烁炉𤇭烂𪹳𫞠争为爷尔床墙牍牵荦牦𪺭犊牺状狭狈𪺽狰犹狲犸呆狱狮𪺷奖独𤞃狯猃狝狞㺍获猎犷兽獭献猕猡𤞤𫞥现雕珐珲玮玚琐瑶莹玛玱𪻲𪻐琏𫞩𬍤𬍡𪻺琎玑瑷珰㻅环玙瑸𫞨玺𫞦璇𪻨𬍛琼珑璎𤦀瓒𤩽瓯瓮产产苏宁亩毕画异画当𪽈畴叠痉酸𪽪疴痖疯疡痪瘗疮疟瘆𪽷疭瘘瘘疗痨痫瘅𤶊愈疠瘪痴痒疖症疬癞癣瘿瘾痈瘫癫发皂皑𤾀疱皲皱杯盗盏尽监盘卢𪾔荡𪾣真眦众𪾢困睁睐眍䁖瞒𥆧瞆睑蒙𪾸𪾦眬瞩矫朱硁硖砗砚埼𥐻硕砀砜确码䂵硙砖硵碜碛矶硗䃅硚硷础𬒈𥐟碍矿砺砾矾𪿫砻秘禄祸祯祎祃御禅礼祢祷秃籼税秆䅉棱禀种称谷䅟稣积颖秾穑秽稳获穞窝洼穷窑窎窭窥窜窍窦灶窃𥩟竖𫁟竞笔笋笕䇲个笺筝节范筑箧筼𥬠筿𬕂笃筛筚𥮾箦𫂆篓蓑箪简𫂃篑箫筜签帘篮𥫣𥬞筹䉤箓篯箨籁笼签笾簖篱箩吁粤粽糁粪粮团粝籴粜纟𫄙纠纪纣𬘓约红纡纥纨纫纹纳纽纾纯纰纼纱纮纸级纷纭纴𬘘𫄛纺䌷扎细绂绁绅纻绍绀绋绐绌𫄟终弦组䌹绊𫟃绗结绝𫄠绦绔绞络绚𫄢给𫄡绒𬘡绖统丝绛绝绢𫄨𦈌绑绡𬘫绠𦈋绨绣𫟄绤𬘩绥䌼捆经𫄧综𬘭缍𫄫绿𫟅绸绻𬘯𬘬线绶维绹绾纲网绷缀彩纶绺绮绽绰绫绵绲缁紧绯𦈏绿绪绬绱缃缄缂线缉缎𫟆缔缗缘𫄬缌编缓缅𫄭纬𦈕缑缈练缏𦈉𦈑缇致缊萦缙缢缒𫄰𦈔绉缣缊缞缚缜缟缛县绦缝𦈚缡缩𬙂𫄳纵缧䌸纤缦絷缕𫄲缥𦈐总绩𫄴绷缫缪𫄶𦈝𰬸缯𦈛织缮缭绕𦈎绣缋𫄤绳绘系𫄱茧缰缳缲缴𫄷𫄣䍁绎𦈡继缤缱䍀𫄸𬙊颣缬纩续累缠缨才𬙋纤𫄹缵𫄥缆钵䓨坛罂坛罚骂罢罗罴羁芈群羟羡义𫅗膻习玩翚翘翙耧耢圣闻联聪声耸聩聂职聍𫆏听聋肃胁脉胫唇𣍰修脱胀肾胨脶脑𣍯肿脚肠腽腘肤䏝胶𦝼腻𪱥胆脍脓脸脐膑𣎑腊胪脏脔臜卧临台与兴举旧馆舱𫇛舣舰舻艰艳刍苎兹荆庄茎荚苋𰰨华庵烟苌莱万荝莴叶荭𫈎荮苇药荤𫇭搜莼莳蒀莅𫇴苍荪席盖𦰏莲苁莼荜𬜬卜参蒌蒋葱茑荫𫈟𫇭荨蒇荞荬芸莸荛𫈵蒉荡芜萧𫈉蓣𫇽蕰𫉁荟蓟芗姜蔷荙莶荐萨䓕苧䓓苔荠蓝荩艺药薮䓖蕴苈𫉄蔼蔺萚蕲芦苏蕴苹藓蔹𦻕茏兰蓠萝蔂𬟁处虚虏号亏虬蛱蜕蚬𬟽蚀猬虾虱蜗蛳蚂萤䗖蝼螀𫋇蛰蝈螨𫋌𫊸虮蝉蛲虫𫊻蛏蚁𧏗蚃蝇虿蝎蛴蝾蚝𧏖蜡蛎𫊮蟏蛊蚕蛮𧑏众蔑术同胡卫冲衮袅里补装里制复裈袆裤裢褛亵𫌀裥裥袯𫋹袄𫋷𫋻裣裆褴袜摆衬𧝝袭襕𫌇核见觃规觅视觇𫌪觋觍觎亲觊觏觐觑𫌭觉𫌨览觌观觞觯触讠订讣计讯讧讨𬣙讦𫍙讱训讪讫托记讹𫍛讶𫍚讼䜣诀讷𫟞讻访设许诉诃诊注证𧮪诂诋𫟟讵诈𫍡诒𫍜诏评诐诇诎诅𬣞词咏诩询诣试诗𬣳诧诟诡诠诘话该详诜𫍣诙诖𫍥诔诛诓夸𫍪志认诳诶诞诱诮语诚诫诬误诰诵诲说𫍨说谁课𫍮𫟡谇𫍬诽𫍧谊訚调谄谆谈诿请诤诹诼谅𬣡论谂谀谍谞谝𬤊谥诨𫍩谔𫍳谛谐谏谕咨𫍱𫍰讳𬤇谙𫍯谌讽诸谚谖诺谋谒谓誊诌𫍸𫍷谎谜𫍲谧谑谡谤谦谥讲谢谣谣谟谪谬谫𫍹𫍴讴𫍵谨谩哗𫟠𰶎𫍻证𫍢谲讥𫍤𬤝谮识谯谭谱𫍽噪𫍦谵毁译议谴护诪誉谫读谉变詟䜩雠谗让谰谶赞谠谳岂竖丰艳猪𫎆豮猫𫎌䝙贝贞贠负财贡贫货贩贪贯责贮贳赀贰贵贬买贷贶费贴贻贸贺贲赂赁贿赅资贾贼赈赊宾赇赒赉赐𫎩赏𧹖赔赓贤卖贱赋赕质赍账赌䞐赖赗赚赙购赛赜𧹗贽赘赟赠𫎫赞赝赡赢赆𫎬赃赑赎赝𫎦赣赃赪赶赵趋趱迹践逾踊跄𫏐跸迹跖蹒踪𫏆跷𫏋跶趸踌跻跃䟢踯跞踬蹰𨀁跹𨅬蹑蹿躜躏躯𨉗车轧轨军𫐄轪轩轫𫐅𨐅轭𫐇𬨂软轷𫐉轸𫐊轱𫐈轴轵轺轲轶轼𫐌较𨐈辂辁辀载轾𪨶辄挽辅轻𫐏𫐐辆辎辉辋辍𫐎辊辇𫐑辈轮辌𫐓辑辏𬨎𫐒输辐辒辗舆辒毂辖辕辘𫐖转𫐕辙轿𫐗辚𫐘轰𫐙辔轹𫐆轳办辞辫辩农回迳这连周进游运过达违遥逊递远溯适𫐷迟迁选遗辽迈还迩边逻逦郏邮郓乡邹邬郧𫑘邓𬩽郑邻郸𫑡邺郐邝酂郦腌酝丑酝蒏糖医酱酦𬪩𫑷酿衅酾酽释厘钅钆钇钌钊钉钋𫟲针𫓥钓钐扣钏𫓦钒𫟳𨰿𬬩钗钍钕钎䥺𬬱钯钫钘钭钥𫓪𫓧钚钠𨱂钝钩钤钣钑钞钮𫟴𫟵𫓨钧𨱁钟钙钬钛钪铌𨱄铈𨱃钶铃钴钹铍钰钸铀钿钾𨱅巨钻铊铉𬬿铇铋铂𫓬钷钳铆铅𫟷钺𫓭钵钩𬬸钲𬭁钼钽𬬹锫铏𫟹铰铒铬𫟸𫓴铪银𫓲𫟻铳铜𫓯𫓰铚𫟶铣铨铢铭铫铦衔铑铷铱铟铵铥铕铯铐铞锐𨱇销锈锑锉铝𰾄锒锌钡𨱈铤铗𬭎锋𫓶铻锊锓𫓵铘锄锃锔锇铓铺锐铖锆锂铽锍锯𬬮钢𬬭锞𨱋录锖锫锩铔锥锕锟锤锱铮锛𫓻𫓽𬭚锬锭锜钱𫓹𫓾锦锚锠锡锢错录锰表铼镎𫓸锝锨锪𨱉钫钔锴锳𫔂炼锅镀𫔄锷铡钖锻锽锸锲锘锹𬭤𨱎锾键锶锗针钟镁锿镅𫟿镑镰𫔅𬭩镕锁镉𫔈锤镈𨱏𫔇镃钨蓥镏铠铩锼镐镇镇𨱍镒镋镍镓鿔𨰾镌镎镞𨱌旋链𨱒镆镙𬭬镠镝铿锵𬭭镗镘镛铲镜镖镂𫔊𫓩錾镚铧镤镪䥽𬭸锈𫔌铙𨱑𫔍𫓱铴𫔎𨱓𨱔镣铹镦镡钟镫镢镨䦅锎锏镄𬭼𫓺镌镰䦃镯镭铁镮铎铛𫔁𫟼镱𰾭铸𫠁镬镔鉴鉴镲锧镴铄镳镥𬬻镧钥镵镶𫔔镊镩锣钻銮凿镢镋长门闩闪闫闬闭开闶𨸂闳闰𨸃闲闲间闵𫔯闸𫠂𫔰阂阁合阀闺闽阃阆闾阅阅𫔴阊阉阎阏阍阈阌阒板暗闱𬮱阔阕阑阇阗𫔶阘闿阖阙闯关阚阓阐辟阛闼陉陕升阵阴陈陆阳陧队阶𬮿陨际𬯎随险𬯀陦隐陇隶只隽虽双雏杂鸡离难云电沾霡𫕥雾𪵣霁雳霭叇灵叆靓静靔腼𫖃靥巩绱秋鞒𫖇缰鞑千鞯韦韧韨韩韪𫠅𫖔韬鞲韫𫖒韵响页顶顷项顺顸须顼颂𫠆颀颃预顽颁顿𬱖颇领颌𬱟颉颐颏𫖯头颒颊颋颕𫖳颔颈颓频颓𩓋𩖖𫖶颗题额颚颜颙颛颜𫖮愿颡颠类颟𫖹颢顾颤颥显颦颅颞颧风飐飑飒𩙥台刮飓𩙪飔飏飖飕𩙫飗飘飙飚𫗋飞饣饥饤饦𫗞饨饪饫饬饭飧饮饴𫗢𫗣饲饱饰饳饺饸饼糍饷养饵饹饻饽馁饿𫗦馂饾𫗧余肴馄馃饯馅𫗠𫗪馆𫗬𫗥糊𫗮糇饧喂馉馇𩠌馎饩馏馊馌馍馒馐馑馓馈馔饥饶飨𫗴餍馋𫗵𫗩馕马驭冯𫘛驮驰驯驲𫘜驳𫘝𬳶𫘟𩧨驻驽驹𬳵驵驾骀驸𩧫驶驼𫘞驷骂骈𫘠𩧲𩧴𬳽𫘡骇骃骆𩧺骎𫘣𬳿骏骋骍𫘤𫘧骓𫘥𫘦骔骒骑骐𬴂𩨀骛骗𩨊𫘩𩨃𬴃𩨈𫘨骙䯄𩨄骞骘骝腾𫘬𫘫𫘪驺骚骟𫘭𫠋骡蓦骜骖骠骢驱骅𩧯骕骁𬴊骣𫘯骄验𫘰惊驿骤驴骧骥骦𫘱骊骉肮髅脏体髌髋发松胡𩭹须𫘽鬓斗闹哄阋阄郁鬶魉魇鱼鱽𫚉鱾𩽹𫚌鲀鲁鲂𫚍鱿鲄𫠐𬶍鲅鲆𫚒𫚑𫚖𬶋鲌鲉鲏鲇鲐鲍鲋鲊鲒鲘鲞鲕𩽾𬶏𬶐䲟𫚓鲖鲔鲛鲑鲜𫚗𫚔鲓𫚛鲪𩾃鲝𫚚鲧鲠𩾁𫚙鲩鲤鲨鲬鲻鲯鲭鲞鲷鲴𫚡鲱鲵鲲鲳鲸鲮鲰𫚞鲶𩾇鲺𩽼鳀𬶟鲫𫚣鳊鳈鲗鳂䲠鲽鳇𬶠𫚢䲡鳅鲾鳄𫚊鳆鳃𫚥鳁鳒鳑鳋鲥𫚕鳏𫚤䲢鳎鳐𫚦鳍鳁鲢鳌鳓鳘𬶭鲦鲣鲹鳗鳛𫚧鳔𬶨鳉𫚋鳙𫠒𩾌鳕鳖𫚪鳟鳝鳜鳞鲟𬶮鲼鲎鲙𫚫鳣鳡鳢鲿鲚𫚈鳠𫚭鳄鲈鲡鸟凫鸠凫鸤凤鸣鸢𫛛𪉃𫛚䴓𫛜𫛞𫛝鸩鸨鸦𫛤鸰𫛡鸵𫁡鸳𪉈鸲鸮鸱鸪𫛣鸯鸭𫛦鸸鸹𪉆𫛩鸻䴕鸿𫛪鸽䴔鸺鸼𫛥𬷕鹀鹃鹆鹁𪉍鹈鹅𫛭鹄鹉𫛨𫛳鹌𫛱鹏鹐鹎雕鹊鹓鹍䴖鸫鹑鹒𫛵𫛶鹋鹙𫛸鹕鹗𬸘鹖鹛𫛷鹜䴗鸧𫛯莺𫛫𬸣鹟鹤鹠鹡鹘鹣鹚鹚鹢鹞鸡𫛽䴘鹝𫜀鹧𪉑鹥鸥鸷鹨𬸦𫜃𫛴鸶鹪𪉊𫜁鹔𬸪鹩鹫鹇鹇𫜄鹬鹰鹭鸴𬸯㶉鹯䴙𫛢鹱鹲𬸚鸬𫛟鹴鹦鹳鹂鸾卤咸鹾碱盐丽麦𪎊麸面面𤿲曲𪎉𪎌曲面𫜑么么黄黉点党黪霉黡黩黾鼋鼌鼍冬鼹齐斋赍齑齿龀龁龂𬹼龅龇龃龆龄出龈啮𫜪龊龉𫜭𬺈𫠜𫜬龋𫜮腭龌𬺓𫜰龙厐庞䶮𫜲龚龛龟𩨎𨱆䜤鿒"
TS_MAP = dict(zip(TS_K, TS_V))


def to_simp(s):
    """繁→简逐字归一；未收录字符原样保留。"""
    return "".join(TS_MAP.get(c, c) for c in s)


def normalize(q):
    """查询归一：繁→简 → 别名→标准词 → 去标点。

    索引与向量均在繁体语料上构建，故查询侧先统一降到简体，
    再由 Engine._expand() 把简体 gram 映射回繁体 gram 命中（见 gram_alias）。
    """
    q = to_simp(q)
    for a, std in REV.items():
        q = q.replace(a, std)
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", " ", q).strip()


def bigrams(text):
    t = re.sub(r"\s+", "", text)
    return [t[i:i+2] for i in range(len(t) - 1)]


def card_feats(text, stop):
    """卡片轻量向量特征：中文单字 + bigram，过滤通用词素。

    原文 LSA 的 Vt 用词表在古汉语语料上训练，对案例卡的现代口语覆盖极低
    （实测卡 question 仅 2–9 个 bigram 在 vocab 内），故主题层另建卡内向量，
    不复用 Vt、不重建 vectors.npz。
    """
    t = re.sub(r"\s+", "", normalize(text))
    grams = [t[i:i+2] for i in range(len(t) - 1)]
    return [g for g in grams + list(t) if len(g) == 1 or g not in stop]


def _ev_tag(ev):
    """史事条目标签：区分三种溯源状态，避免把非库文背景与待补卷混为一谈。

    已入库  —— 卷次在本库，可溯源到原文单元；
    背景注  —— src=='bg'：制度史/评述性背景，明示非本库原句，不是「待补卷」
               （补卷也补不出这句话，它本就非库文）；
    待补卷  —— 纲外卷次，确有对应库文但尚未审核入库。
    """
    if ev.get("src") == "bg":
        return "背景注"
    return "已入库" if ev.get("ingested") else "待补卷"


class Engine:
    def __init__(self):
        # 全量预加载，避免线程间共享 SQLite 连接
        con = sqlite3.connect(DB)
        con.row_factory = sqlite3.Row
        self.units = [dict(r) for r in con.execute("SELECT * FROM units ORDER BY uid")]
        # 倒排表 -> {gram: [(uid_idx, tf), ...]}
        self.inv = {}
        for r in con.execute("SELECT gram,uid,tf FROM inv"):
            self.inv.setdefault(r[0], []).append((r[1], r[2]))
        con.close()
        self.uids = [u["uid"] for u in self.units]
        self.uid2i = {u: i for i, u in enumerate(self.uids)}
        self.byuid = {u["uid"]: u for u in self.units}

        d = np.load(VEC)
        self.vocab = {g: i for i, g in enumerate(d["vocab"])}
        self.idf = d["idf"]
        self.Vt = d["Vt"]
        self.sem = d["sem"]
        # 逆别名：简体 gram -> 索引中的繁体 gram 列表。
        # 索引（inv/vocab）建自繁体语料，查询经 normalize() 降为简体后对不上；
        # 这里把「繁体 gram 转简体」的反查表建在内存，免重建 DB/向量，~40 行。
        self.gram_alias = {}
        for src_keys in (self.inv, self.vocab):
            for g in src_keys:
                sg = to_simp(g)
                if sg != g:
                    self.gram_alias.setdefault(sg, []).append(g)

    def _expand(self, grams):
        """简体 gram 及（若可）其繁体别名，二者都要参与检索。"""
        out = []
        for g in grams:
            out.append(g)
            for a in self.gram_alias.get(g, ()):
                if a not in out:
                    out.append(a)
        return out

    def lexical(self, q, topk=40):
        """bigram 词法召回：BM25 近似打分。"""
        grams = [g for g in self._expand(bigrams(q)) if g in self.inv]
        if not grams:
            return {}
        scores = {}
        N = len(self.units)
        for g in grams:
            rows = self.inv[g]
            df = len(rows)
            idf = np.log((N - df + 0.5) / (df + 0.5) + 1)
            for uid, tf in rows:
                scores[uid] = scores.get(uid, 0) + idf * (1 + np.log(tf))
        return dict(sorted(scores.items(), key=lambda x: -x[1])[:topk])

    def semantic(self, q, topk=40):
        """LSA 语义召回：查询投影到潜在空间后余弦相似度。"""
        grams = [g for g in self._expand(bigrams(q)) if g in self.vocab]
        if not grams:
            return {}
        v = np.zeros(len(self.vocab), dtype=np.float32)
        for g in grams:
            j = self.vocab[g]
            v[j] += 1 + np.log(self.idf[j])
        n = np.linalg.norm(v)
        if n > 0:
            v /= n
        qsem = v @ self.Vt.T
        qn = np.linalg.norm(qsem)
        if qn > 0:
            qsem /= qn
        sims = self.sem @ qsem
        order = np.argsort(-sims)[:topk]
        return {self.uids[i]: float(sims[i]) for i in order if sims[i] > 0.01}

    @staticmethod
    def rrf(a, b, k=60, w_bm25=W_BM25, w_lsa=W_LSA, protect=PROTECT_HEAD):
        """RRF 融合 + 受保护头部：
          - a（BM25 命中）取前 `protect` 名为受保护头部，顺序固定、永不被 LSA 反超；
          - 其余单元（BM25 前 protect 名之后 + LSA 专属单元）按加权 RRF 分排序；
          - score = w_bm25·Σ_bm25 1/(k+rank) + w_lsa·Σ_lsa 1/(k+rank)。
        向 BM25 加权 2:1 + 头部保护，修复 3M 语料下 LSA 噪声顶替正确 top-3 的问题；
        LSA 仅在头部之后作为召回扩展贡献。权重/保护数经模块常量 W_BM25/W_LSA/
        PROTECT_HEAD 控制；门禁阈值不在此处。
        """
        head = list(a[:protect])
        protected = set(head)
        out = {}
        for rank, uid in enumerate(a, 1):
            out[uid] = out.get(uid, 0) + w_bm25 / (k + rank)
        for rank, uid in enumerate(b, 1):
            out[uid] = out.get(uid, 0) + w_lsa / (k + rank)
        body = [uid for uid, _ in sorted(out.items(), key=lambda x: -x[1])
                if uid not in protected]
        return {uid: out[uid] for uid in head + body}

    def search(self, query, topk=5):
        q = normalize(query)
        if not q:
            return []
        lex = self.lexical(q)
        sem = self.semantic(q)
        fused = self.rrf(list(lex), list(sem))
        results = []
        for uid, score in list(fused.items())[:topk]:
            d = dict(self.byuid[uid])
            d["score"] = round(score, 5)
            d["lex_hit"] = round(float(lex.get(uid, 0)), 3)
            d["sem_hit"] = round(sem.get(uid, 0), 3)
            # 命中片段：展示查询词实际命中的位置上下文，避免长单元开头看似不相关
            text = d["text"]
            grams = [g for g in self._expand(bigrams(q)) if g in text]
            if grams:
                pos = min(text.find(g) for g in grams if text.find(g) >= 0)
                lo, hi = max(0, pos - 24), min(len(text), pos + 60)
                d["excerpt"] = ("…" if lo > 0 else "") + text[lo:hi].strip() + ("…" if hi < len(text) else "")
            else:
                d["excerpt"] = text[:84].strip() + ("…" if len(text) > 84 else "")
            results.append(d)
        return results

    def evidence(self, query):
        """证据充分性门禁：查询词的命中覆盖是否足以支撑作答。

        方案红线「无据拒答」的工程落地。误召回典型：查询「魏征谏唐太宗」，
        仅「太宗」1 个 bigram 命中（1/5），LSA 语义投影到无关文档，
        若不设门禁会返回假答案。
        """
        # 繁简归一：与 search()/lexical() 共用同一套 gram 扩展。索引 inv 建自
        # 繁体语料，查询已降为简体；若不扩展，「疏广」这类简体查询在 evidence
        # 门禁里永远查不到（hit=[]、cov=0），会在 search 已命中的情况下仍判
        # 「无据拒答」，与繁简归一目标自相矛盾。
        # 注意：分母仍用原始 bigram 数（不把繁简别名计入 ngram），否则
        # 「疏广」会被扩成 2 个 gram，令 len(grams)==1 的单 gram 特例失效。
        orig = list(dict.fromkeys(bigrams(normalize(query))))
        if not orig:
            return False, 0, 0, []
        # 一个原始 bigram 只要有任一繁简别名落在倒排表内即算命中
        hit = [g for g in orig if any(a in self.inv for a in self._expand([g]))]
        coverage = len(hit) / len(orig)
        # 门槛：至少 2 个不同 bigram 命中；查询本身仅 1 个 bigram 时要求全部命中
        sufficient = (len(hit) >= 2) or (len(orig) == 1 and len(hit) == 1)
        return sufficient, round(coverage, 3), len(orig), hit

    # ---------- 管理主题层（案例卡）情境检索 ----------
    CARD_DIR = os.path.join(BASE, "案例卡")

    # 基础情境映射（内置）；新卡可在 JSON 内用 _situation_map 字段扩充，自动合并
    SITUATION_MAP = {
        "元老": ["退休元老", "致仕", "挂帅", "元老"], "挂帅": ["挂帅", "镇场", "董事长不理事"],
        "退": ["致仕", "善后安置", "元老恋栈"], "在职": ["在职", "公务员", "事业单位"],
        "经商": ["在职官员经商", "代持", "利益冲突"], "持股": ["代持", "亲属持股", "利益冲突"],
        "参股": ["参股不控股", "合资", "股权控制"], "推广": ["复制失控", "推恩", "中央地方"],
        "控制": ["印章共管", "财务委派", "垂直监督"], "全国": ["复制失控", "推恩", "郡县制"],
        "合作": ["合资", "参股不控股"], "合资": ["合资", "参股不控股"],
    }

    # 近义触发词扩充（2026-12-14）：只补「口语近义词 → 卡关键词」映射，
    # 不改 S_HARD / score 公式、不放宽准入线；每条都指向单一卡，避免串台。
    SITUATION_MAP.update({
        # T04 继任梯队与交接班
        "接得上": ["继任梯队", "交接班", "权力交接", "交棒"],
        "没人接": ["继任梯队", "交接班", "权力交接"],
        "没人接手": ["交接班", "权力交接", "关键岗位"],
        "后继无人": ["继任梯队", "接班", "梯队培养"],
        "青黄不接": ["继任梯队", "接班", "梯队培养"],
        "断档": ["继任梯队", "接班", "梯队培养"],
        # T06 关键骨干离职
        "想单干": ["核心人员离职", "人才流失", "要离职"],
        "要走": ["核心人员离职", "要离职", "人才流失"],
        # T09 功高震主
        "猜忌": ["功高震主", "被猜忌", "功高震主自保"],
        "架空": ["功高震主", "被防", "功高震主自保"],
        # T03 参股不控股
        "踢出局": ["股权控制", "参股不控股", "董事会席位"],
        # T07 借名行事
        "牌子": ["借名行事", "名实分离", "挂靠"],
        # T10 一步到位的诱惑
        "一口吃成": ["一步到位", "急功近利", "短视决策"],
        "赌把大的": ["赌一把", "一步到位", "短视决策"],
        # T08 贵人/支持者
        "大牌": ["关键支持者", "贵人撤退", "盟友撤退"],
        # T10 一口吃不成胖子
        "吃成胖子": ["一步到位", "急功近利", "短视决策", "追求名分"],
        # T09 被架空（口语近义，具体短语歧义低）
        "被架空": ["功高震主", "被防", "功高震主自保", "上位者防你"],
        # T09「领导架空」口语：query 中「被领导架空」含「领导架空」但不含连续的
        # 「被架空」，只有泛化词「架空」(amb=3) 命中被罚 0.5，L 上不到 L_STRONG。
        # 补这条歧义低的歧义词干，让长句走干净键。
        "领导架空": ["功高震主", "被防", "功高震主自保", "上位者防你"],
        # 修正：以下两条原映射误指了不存在的关键词，改为 T09 真实关键词
        "功劳太大": ["功高震主", "功高震主自保", "业绩太突出"],
        "做大了": ["功高震主", "功高震主自保", "业绩太突出"],
    })

    # ---------- 触发层调优参数（单一口径；不读写卡片 JSON / vectors.npz） ----------
    # 只过滤 bigram 通道，完整关键词不受影响；"名义/身份/编制/在职/合作"是卡片
    # 完整关键词的组成部分，不能全局停用，改由映射置信度处理。
    STOP_BIGRAMS = {"如何", "怎么", "什么", "是否", "能否", "可以", "应该", "现在",
                    "我们", "一个", "这个", "问题", "情况", "公司", "服务", "对外"}
    # 泛化触发词：字面覆盖广、易把别卡带出来（如 合作→T03、上游→T07）
    WEAK_TRIGGERS = {"合作", "合资", "全国", "控制", "推广", "上游", "上游是一家"}
    MAP_CONF = 0.35          # 映射命中词的基础置信度（原为 1.0，虚高主因）
    AMBIG_PENALTY = 0.5      # 触发词出现在 >=2 张卡（数据驱动判歧义）
    WEAK_PENALTY = 0.5       # 泛化触发词再降一档
    RESIDUAL_W = 0.25        # 散 bigram 单价（完整关键词=1.0）
    RESIDUAL_CAP = 0.6       # 单卡散 bigram 贡献上限，抑制长卡堆分
    ALPHA = 0.5              # 词法 L / 整句语义 S 的融合权重
    L_MIN = 0.15             # 词法准入线
    L_STRONG = 0.25          # 词法充分线：L 达此值时可越过语义软下限（词面证据足够强）
    S_SOFT = 0.10            # 语义软下限（与 L_MIN 联合准入）
    S_HARD = 0.28            # 纯语义兜底准入线（零字面命中时）
    ACCEPT = 0.20            # 终分门槛
    DELTA = 0.15             # 多卡裁决：top1-top2 < DELTA 才保留第二张
    SITUATION_MARKERS = ("如何", "怎么", "怎样", "怎么办", "能否", "可不可以",
                         "该不该", "要不要", "是否", "什么办法", "如何处理", "怎么处理",
                         "多少", "几", "为什么", "多少钱", "价格", "价钱")
    # 史料问句短路：纯史料问法不走情境拒答，保留现网原文检索链路
    HISTORY_MARKERS = ("卷", "第", "年", "帝", "王", "使", "伐", "谏", "诏",
                       "侯", "将", "军", "即位", "在位", "主")
    # 史料短路标记拆强/弱：强标记歧义低，直接判史料问句；弱标记「年」「第」过于通用，
    # 仅在不含现代时间词时才作为史料判据，否则「今年黄金价格」「明年房价」会被误判纯
    # 史料问句、滑过域外门禁走原文层（"无据拒答"红线破口）。古年份问句（贞明三年/
    # 公元六二六年）不含现代时间词，仍靠弱标记「年」正常识别。
    HISTORY_STRONG = ("卷", "帝", "王", "使", "伐", "谏", "诏", "侯", "将", "军",
                      "即位", "在位", "主")
    HISTORY_WEAK = ("年", "第")
    MODERN_TIME_MARKERS = ("今年", "明年", "去年", "前年", "今天", "明天", "昨天",
                           "本周", "上周", "本月", "上月", "这周", "下周", "下月")
    MANAGEMENT_MARKERS = ("公司", "合伙", "团队", "骨干", "离职", "甲方", "乙方",
                          "股东", "董事", "股权", "编制", "退休", "接班", "交班",
                          "元老", "老板", "上游", "下游", "分包", "项目", "服务",
                          "合作", "身份", "名义", "挂靠", "内耗", "派系", "大哥", "傍")
    # 域外/现代生活商业主题词：命中即判为域外情境问句（R1 拒答），不再滑入原文层。
    # 「价格」「价钱」已并入 SITUATION_MARKERS，此处不重复；「Python」大小写各一，
    # 因 normalize() 不改大小写。构成史事问法（含 HISTORY_MARKERS）时不在此拦截。
    OUT_OF_SCOPE_MARKERS = ("预算", "金价", "股市", "股票", "房价", "工资", "薪水",
                            "装修", "菜谱", "食谱", "编程", "python", "Python", "减肥",
                            "天气", "快递", "发票", "报税", "社保", "公积金", "考试", "作业")

    def load_theme(self):
        """自动发现案例卡目录内所有 *.json；保留原始 keywords，一次性建索引。"""
        if getattr(self, "_theme_idx", None) is not None:
            return self._theme_idx["cards"]
        import glob as _glob
        cards, smap = [], {}
        for fp in sorted(_glob.glob(os.path.join(self.CARD_DIR, "*.json"))):
            try:
                data = json.load(open(fp, encoding="utf-8"))
            except Exception:
                continue
            smap.update(data.get("_situation_map", {}))
            for c in data.get("cards", []):
                smap.update(c.get("_situation_map", {}))
                kws_raw = list(c.get("keywords", []))
                kws = set(kws_raw)
                for w in kws_raw:
                    kws |= set(bigrams(w))
                cards.append(dict(id=c.get("id"), title=c.get("title"), question=c.get("question", ""),
                                   events=c.get("events", []), advice=c.get("advice", ""),
                                   contemporary=c.get("contemporary"),
                                   keywords=kws_raw, kw_set=kws, src=os.path.basename(fp)))
        self._extra_situation = smap
        self._theme_idx = self._build_card_index(cards)
        return cards

    def _theme(self):
        """懒加载并返回主题层索引（幂等）。"""
        if getattr(self, "_theme_idx", None) is None:
            self.load_theme()
        return self._theme_idx

    def _build_card_index(self, cards):
        """建卡级 IDF、触发词歧义度与卡内轻量情境向量；纯内存，不写盘。"""
        n = len(cards)
        # 卡级 DF：df=出现在几张卡的 kw_set 里；df>=4 丢弃，3->0.4，2->0.7
        df = Counter()
        for c in cards:
            df.update(set(c["kw_set"]))
        idf = {g: math.log((n + 1) / (df[g] + 1)) + 1 for g in df}
        mx = max(idf.values()) if idf else 1.0
        idf = {g: v / mx for g, v in idf.items()}
        for g, d in list(df.items()):
            if d >= 4:
                idf.pop(g, None)
            elif d == 3:
                idf[g] *= 0.4
            elif d == 2:
                idf[g] *= 0.7

        full_map = dict(self.SITUATION_MAP)
        full_map.update(getattr(self, "_extra_situation", {}))
        # 触发词歧义度：出现在 >=2 张卡的题面/关键词即视为全局歧义词
        amb = {}
        for phrase in full_map:
            amb[phrase] = sum(1 for c in cards
                              if phrase in (c["title"] + c["question"] + " ".join(c["keywords"])))

        # 卡内向量：title + question + keywords 的单字/bigram TF-IDF（question 为主信号）
        docs = [card_feats(c["title"] + " " + c["question"] + " " + " ".join(c["keywords"]),
                           self.STOP_BIGRAMS) for c in cards]
        sdf = Counter()
        for d in docs:
            sdf.update(set(d))
        sv = {g: i for i, g in enumerate(sdf)}
        sf = {g: math.log((n + 1) / (d + 1)) + 1 for g, d in sdf.items()}
        S = np.zeros((n, len(sv)), dtype=np.float32)
        for i, d in enumerate(docs):
            tf = Counter(d)
            for g, cnt in tf.items():
                S[i, sv[g]] = (1 + math.log(cnt)) * sf[g]
        S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
        return dict(cards=cards, full=full_map, idf=idf, amb=amb, S=S, sv=sv, sf=sf)

    def _card_vec(self, text):
        """查询投影到卡内轻量向量空间，与 _build_card_index 同一套特征与权重。"""
        ix = self._theme_idx
        tf = Counter(card_feats(text, self.STOP_BIGRAMS))
        v = np.zeros(len(ix["sv"]), dtype=np.float32)
        for g, cnt in tf.items():
            if g in ix["sf"]:
                v[ix["sv"][g]] = (1 + math.log(cnt)) * ix["sf"][g]
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def theme_search(self, query, topk=3):
        """情境检索：词法概念分 L + 整句情境语义分 S，单一打分/准入/裁决口径。"""
        ix = self._theme()
        cards = ix["cards"]
        q_raw = normalize(query)
        q_compact = re.sub(r"\s+", "", q_raw)
        qk = {g for g in bigrams(q_raw) if g not in self.STOP_BIGRAMS}

        # 旧 matched 口径原样保留（扩展词参与），供展示兼容；新字段另算。
        qk_legacy = set(bigrams(q_raw))
        for phrase, kws in ix["full"].items():
            if phrase in query:
                for kw in kws:
                    qk_legacy.add(kw)
                    qk_legacy |= set(bigrams(kw))

        # 映射词只作弱证据，不再把其 bigram 免费灌进概念通道
        mapped = {}
        for phrase, kws in ix["full"].items():
            if phrase in q_raw:
                conf = self.MAP_CONF
                if ix["amb"].get(phrase, 0) >= 2:
                    conf *= self.AMBIG_PENALTY
                if phrase in self.WEAK_TRIGGERS:
                    conf *= self.WEAK_PENALTY
                for kw in kws:
                    mapped[kw] = max(mapped.get(kw, 0.0), conf)

        qv = self._card_vec(q_raw)
        out = []
        for i, c in enumerate(cards):
            L, covered = 0.0, set()
            direct, weak, residual = [], [], set()
            for kw in c["keywords"]:
                conf = 1.0 if kw in q_compact else mapped.get(kw, 0.0)
                if conf <= 0:
                    continue
                if conf == 1.0:
                    direct.append(kw)
                else:
                    weak.append(kw)
                L += conf * ix["idf"].get(kw, 0.8)
                covered |= set(bigrams(kw))
            residual = {g for g in (qk | {g for k in mapped for g in bigrams(k)})
                        if g in c["kw_set"] and g not in covered}
            L += min(self.RESIDUAL_CAP,
                     sum(self.RESIDUAL_W * ix["idf"].get(g, 0.5) for g in residual))
            total = sum(ix["idf"].get(k, 0.8) for k in c["keywords"])
            L = L / math.sqrt(total) if total else 0.0

            S = float(ix["S"][i] @ qv)
            score = self.ALPHA * L + (1 - self.ALPHA) * S
            # 词法充分（L >= L_STRONG）时，口语近义问法 S 天然接近 0，融合分会把
            # 已充分的词面证据稀释到 ACCEPT 之下（0.5*0.28≈0.14 < 0.20），与
            # 「L 达 L_STRONG 即越过语义软下限」的准入语义自相矛盾。此处以 L 作
            # 为终分下限（不改 ALPHA 公式、不改 S_HARD），仅对词法已充分者生效，
            # 不影响 S 主导的纯语义命中。
            final = max(score, L) if L >= self.L_STRONG else score
            admit = (((L >= self.L_MIN and S >= self.S_SOFT) or S >= self.S_HARD
                      or L >= self.L_STRONG) and final >= self.ACCEPT)
            if not admit:
                continue

            d = dict(c)
            d.pop("kw_set", None)
            d.pop("keywords", None)
            d["matched"] = sorted(qk_legacy & c["kw_set"])[:8]
            d["matched_original"] = sorted(qk & c["kw_set"])[:8]
            d["score"] = round(final, 3)
            d["lex_score"] = round(L, 3)
            d["sem_score"] = round(S, 3)
            if direct:
                reason = "直接命中关键词：" + "、".join(direct[:3]) + f"；情境语义相似度 {S:.2f}"
            elif weak:
                reason = "命中情境扩展词（已降权）：" + "、".join(weak[:3]) + f"；情境语义相似度 {S:.2f}"
            elif residual:
                reason = "命中词素：" + "、".join(sorted(residual)[:4]) + f"；情境语义相似度 {S:.2f}"
            else:
                reason = f"整句情境语义接近（{S:.2f}），无字面命中"
            d["reason"] = reason
            d["confidence"] = "high" if final >= 0.8 else ("medium" if final >= 0.55 else "low")
            out.append(d)

        out.sort(key=lambda x: -x["score"])
        # 多卡裁决：分差小于 DELTA 才附带弱二卡，否则只返回 top1
        if len(out) > 1 and (out[0]["score"] - out[1]["score"]) >= self.DELTA:
            out = out[:1]
        return out[:topk]

    def _is_situation_query(self, query):
        """情境问句判定：疑问词 / 任一触发词 / S_max>=0.10 任一成立即为情境问句。

        纯史料问句（卷次/人物/年号/史事动词且无企业治理角色词）短路，保留原文链路。
        """
        q = normalize(query)
        # 有效史料判据：强标记直接算；弱标记「年/第」仅在不含现代时间词时才算——
        # 避免「今年黄金价格」「明年房价」被误判纯史料问句而滑过域外门禁。
        modern_time = any(m in q for m in self.MODERN_TIME_MARKERS)
        hist = (any(m in q for m in self.HISTORY_STRONG)
                or ((not modern_time) and any(m in q for m in self.HISTORY_WEAK)))
        if hist and not any(m in q for m in self.MANAGEMENT_MARKERS):
            return False
        # 域外主题拒答门禁（"无据拒答"红线）：现代生活/商业词且不构成史事问法时，
        # 直接判为域外情境问句，交 answer() 的 R1 分支如实拒答；避免「预算多少」
        # 「黄金价格」这类高词频 bigram 被原文层 search()+evidence() 门禁误放行。
        if any(m in q for m in self.OUT_OF_SCOPE_MARKERS) and not hist:
            return True
        if any(m in q for m in self.SITUATION_MARKERS):
            return True
        ix = self._theme()
        if any(p in q for p in ix["full"]):
            return True
        qv = self._card_vec(q)
        smax = max((float(ix["S"][i] @ qv) for i in range(len(ix["cards"]))), default=0.0)
        # 兜底阈值不等于情境问句。纯人名/短专名（如「疏广」「唐太宗」「韩信」）在
        # 繁体语料的卡向量上 smax 可达 0.10–0.12，会把查证类提问误判成情境问句，
        # 经 R1 拒答短路，永远走不到原文层——这与繁简归一「简体查得回原文」的
        # 目标冲突。约束兜底仅对「含管理角色词」或「长度>=5 的描述性问法」生效，
        # 实测 25 条口语问法中仅「小团队搞山头」1 条依赖兜底且含管理词，不受影响。
        descriptive = len(re.sub(r"\s+", "", q)) >= 5
        if not (any(m in q for m in self.MANAGEMENT_MARKERS) or descriptive):
            return False
        return smax >= self.S_SOFT

    def history_terms(self):
        """库内案例卡史事专名黑名单（3–4 字 gram 集合），供 LLM 引导段做白名单校验。

        只取自本库案例卡 events[].name——即库内已存在的史事专名；模型引导段若出现
        其中任一 gram，说明它把史事写进了改写建议，越过「不新增史实」红线。
        纯本地构建、缓存，不引入任何外部调用。
        """
        cached = getattr(self, "_hist_terms", None)
        if cached is not None:
            return cached
        terms = set()
        for c in self._theme()["cards"]:
            for ev in c.get("events", []):
                for m in re.finditer(r"[\u4e00-\u9fff]{3,}", ev.get("name", "")):
                    s = m.group(0)
                    for n in (3, 4):
                        for i in range(len(s) - n + 1):
                            terms.add(s[i:i + n])
        self._hist_terms = terms
        return terms

    def suggest_rewrite(self, query):
        """纯本地判定「治理情境问句但无卡命中」，返回最近邻卡 + 改写建议；否则 None。

        不引入 LLM。仅在"非域外/生活"的治理情境问句、且 theme_search 零候选时给引导；
        域外/生活问句（OUT_OF_SCOPE_MARKERS 命中）返回 None，交本地三段式拒答、LLM 不介入。
        字段：kind / closest_theme_id（相似度<0.15 为 None）/ closest_title / closest_score /
        reason / all_titles / all_ids。
        """
        q = normalize(query)
        if any(m in q for m in self.OUT_OF_SCOPE_MARKERS):
            return None
        if not self._is_situation_query(query):
            return None
        if self.theme_search(query, 2):
            return None                        # 已命中卡 → 不需要改写引导
        ix = self._theme()
        cards = ix["cards"]
        qv = self._card_vec(q)
        best_i, best_s = None, 0.0
        for i, c in enumerate(cards):
            s = float(ix["S"][i] @ qv)
            if s > best_s:
                best_i, best_s = i, s
        closest_id = cards[best_i]["id"] if (best_i is not None and best_s >= 0.15) else None
        closest_title = cards[best_i]["title"] if best_i is not None else None
        total = len(cards)
        if closest_id:
            reason = (f"本库当前 {total} 张卡都不匹配，最接近 {closest_id} {closest_title}"
                      f"（相似度 {best_s:.2f}）。建议补充人物身份/关键动作/行业背景后改写再问。")
        else:
            reason = (f"本库当前 {total} 张卡都不匹配。请补充更具体的人物身份、关键动作"
                      "或行业背景后再问。")
        return {"kind": "situational",
                "closest_theme_id": closest_id,
                "closest_title": closest_title,
                "closest_score": round(best_s, 3),
                "reason": reason,
                "all_titles": [f"{c['id']} {c['title']}" for c in cards],
                "all_ids": [c["id"] for c in cards],
                "history_terms": sorted(self.history_terms())}

    @staticmethod
    def _theme_map(query, themes):
        """把命中情境卡拼成脑图树（根=用户问题，一层=卡，二层=情境/史事/对本局/当代印证）。

        纯组装，不引入任何模型调用；每个史事叶子带卷次与〔已入库/待补卷〕标记，
        便于前端可视化与人工溯源。与 _theme_text 同一数据源（themes 来自 theme_search，
        含 question/events/advice/contemporary 全字段）。
        """
        branches = []
        for t in themes:
            kids = [{"name": "情境", "sub": t.get("question", "")}]
            for ev in t.get("events", []):
                tag = _ev_tag(ev)
                kids.append({
                    "name": ev.get("name", ""),
                    "sub": f"{ev.get('vol', '')}〔{tag}〕",
                    "children": [
                        {"name": "处置", "sub": ev.get("handling", "")},
                        {"name": "边界", "sub": ev.get("boundary", "")},
                    ]})
            kids.append({"name": "对本局", "sub": t.get("advice", "")})
            cp = t.get("contemporary")
            if cp:
                lab = cp.get("label", "非史实")
                if "非史实" not in lab:
                    lab = lab + "（非史实）"
                kids.append({"name": f"当代印证〔{lab}〕", "sub": cp.get("case", "")})
            branches.append({
                "name": f"{t.get('id', '')}·{t.get('title', '')}",
                "sub": f"相似度 {t.get('score', '')}｜置信 {t.get('confidence', '')}",
                "children": kids})
        return {"root": query, "kind": "theme", "branches": branches}

    @staticmethod
    def _theme_text(themes):
        lines = ["【命中的管理情境案例卡】"]
        for i, t in enumerate(themes, 1):
            lines.append(f"\n〔{i}〕{t['id']}·{t['title']}\n情境：{t['question']}")
            for ev in t["events"]:
                tag = f"〔{_ev_tag(ev)}〕"
                lines.append(f"  · {ev['name']}（{ev['vol']}）{tag}")
                lines.append(f"    处置：{ev['handling']}")
                lines.append(f"    边界：{ev['boundary']}")
            lines.append(f"  ▶ 对本局：{t['advice']}")
            cp = t.get("contemporary")
            if cp:
                tag = cp.get("label", "非史实")
                # label 若已含"非史实"则不再重复加前缀，避免"当代印证（当代印证（非史实））"
                tagshort = tag if "非史实" in tag else f"{tag}（非史实）"
                lines.append(f"  ◆ 当代印证 [{tagshort}]：{cp.get('case', '')}")
                lines.append(f"    （来源：{cp.get('source', '公开案例，非本库古籍内容')}）")
        lines.append("\n【说明】『对本局』与『当代印证』均为基于史事的提炼解读，非原文直引；当代印证非史实，仅作管理对照。史事条目标注：〔已入库〕=本库有原文可溯源；〔背景注〕=制度史/评述性背景，非本库原句；〔待补卷〕=纲外卷次，引用前须补对应卷核对原文。（若本卡与你的问题不符，可补充更具体的情境词——如人物身份、关键动作、所在行业——再问一次；本库不会仅凭相似词面强行套用。）")
        return "\n".join(lines)

    def answer(self, query):
        """检索式问答：主题层单一口径准入 → 情境拒答 → 原文检索+溯源。"""
        # R0 空词素
        if not normalize(query).strip():
            return {"ok": False, "theme": False,
                    "text": "未能识别有效的提问词素，请补充卷次、人物或具体情境后再问。",
                    "sources": [], "themes": []}

        themes = self.theme_search(query, 2)
        if themes:
            return {"ok": True, "theme": True, "text": self._theme_text(themes),
                    "sources": [], "themes": [dict(id=t["id"], title=t["title"], matched=t["matched"],
                                                   score=t["score"], confidence=t["confidence"],
                                                   reason=t["reason"], matched_original=t["matched_original"])
                                              for t in themes],
                    "map": self._theme_map(query, themes)}
        # R1 情境问句零准入：如实拒答，不回退原文层，不牵强类比
        if self._is_situation_query(query):
            return {"ok": False, "theme": False,
                    "text": ("本库未找到与你的情境可靠对应的史事；为避免牵强类比，不给出类比回答。"
                             "请补充更具体的人物身份、关键动作或行业背景后再问。"),
                    "suggested_rewrite": self.suggest_rewrite(query),
                    "sources": [], "themes": []}

        rs = self.search(query, topk=3)
        sufficient, coverage, ngram, hit = self.evidence(query)
        if not rs or rs[0]["score"] < 0.008:
            return {"ok": False, "theme": False,
                    "text": "知识库未检索到相关记载，无法作答。请补充卷次/人物/年份，或换用原文中的关键词。",
                    "sources": [], "themes": []}
        # R2 证据不足（原口径保留）
        if not sufficient or rs[0]["lex_hit"] < 5:
            return {"ok": False, "theme": False,
                    "text": (f"证据不足，暂不作答：查询 {ngram} 个词素中仅命中 {len(hit)} 个"
                             f"（覆盖率 {coverage:.0%}），不足以定位可靠史实。"
                             "请补充卷次、年份或原文中的完整人名/事件名。"),
                    "sources": [], "themes": [],
                    "evidence": {"coverage": coverage, "hits": hit}}
        lines = ["【检索到的相关记载】"]
        sources = []
        for i, r in enumerate(rs, 1):
            loc_label = r.get("cite_loc") or f"djvu第{r['page']}叶"
            cite = f"《资治通鉴·{r['vol']}》 {loc_label} [{r['uid']}]"
            lines.append(f"\n〔{i}〕{r['text']}\n　　溯源：{cite}")
            sources.append(dict(uid=r["uid"], vol=r["vol"], page=r["page"], cite=cite))
        lines.append("\n【说明】以上为原文片段与溯源定位。管理解读需人工基于史实撰写，本库不自动推断。")
        return {"ok": True, "theme": False, "text": "\n".join(lines),
                "sources": sources, "themes": [],
                "map": {"root": query, "kind": "raw",
                        "branches": [
                            {"name": f"原文〔{i}〕",
                             "sub": r.get("cite_loc") or f"djvu第{r['page']}叶",
                             "children": [
                                 {"name": "原文片段", "sub": r["text"][:180]},
                                 {"name": "溯源", "sub": cite}]}
                            for i, r in enumerate(rs, 1)]}}

    def stats(self):
        return json.load(open(BASE + "/meta.json", encoding="utf-8"))


if __name__ == "__main__":
    e = Engine()
    print("=== 知识库统计 ===")
    print(json.dumps(e.stats(), ensure_ascii=False, indent=2))
    for q in ["秦王使甘茂伐韩", "纳谏", "贞明三年蜀主", "魏征谏唐太宗"]:
        print("\n=== 检索:", q, "===")
        for r in e.search(q, 3):
            print(f"  {r['score']:.4f} [{r['uid']}] {r['text'][:50]}...")
        a = e.answer(q)
        print("  问答:", "OK" if a["ok"] else "拒答", "|", a["text"][:40])
