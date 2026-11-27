# Legacy font decoding tables

Lookup order in `legacy_tables.route`: published table first; a hand label or guess only fills codes the table leaves as typed.

## Table kinds

- **padma** (145 font keys): Padma (Mozilla Public License), encodings/*.js: Telugu, Devanagari, Tamil, Bengali, Malayalam, Gurmukhi newspaper and DTP fonts
- **preeti** (34 font keys): Preeti-family rules (Nepali / Hindi legacy fonts), tables/preeti.json
- **ml** (175 font keys): Malayalam ML-TT / ML-Revathi family maps, tables/ml/
- **nudi** (0 font keys): Nudi / Baraha Kannada, tables/nudi.json
- **bijoy** (0 font keys): Bijoy / SutonnyMJ Bangla, tables/bijoy.json
- **geet** (2 font keys): Geetanjali Bangla, tables/geetanjali.json
- **pun** (14 font keys): Punjabi converters (Anmol Lipi, Asees, Chatrik, Joy, Satluj ...), tables/punjabi/
- **chain** (21 font keys): ordered replace chains: Open-SL Sinhala, OdiaWikimedia/Converter (GPL-3), tables/chains.json
- **tbl** (1 font keys): UTFC Tibetan .tbl (GPL-3), tables/tibetan/
- **map** (8 font keys): plain key -> letter maps (Georgian Nusx, Tibetan Chogyal, Win Innwa Myanmar from python-myanmar), tables/charmaps.json
- **cp** (54 font keys): a Windows / Mac code page
- **priya** (16 font keys): Priyaanka Telugu, tables/priyaanka.json
- **labelled** (253 font keys): read glyph by glyph from the pictures (tests/legacy_label, tools/export_labelled.py), tables/labelled.json

## Font keys

| font key | tables |
|---|---|
| 005arap | preeti:preeti |
| 2surendra | preeti:preeti |
| 4ckesarijag | labelled:12 by hand + 0 guessed |
| 4ckesarijagran | labelled:12 by hand + 0 guessed |
| 4ckesarijagranblack | labelled:12 by hand + 0 guessed |
| aaadurga | padma:aaadurga |
| aaadurgax | padma:aaadurgax |
| aaadurgaxx | padma:aaadurgaxx |
| aabpbengali | padma:aabpbengali |
| aabpbengalix | padma:aabpbengalix |
| aabpbengalixx | padma:aabpbengalixx |
| aakriti | preeti:preeti |
| aaradhana | labelled:4 by hand + 10 guessed |
| aarti | padma:aarti |
| acadnusx | map:georgian |
| adarshalipi | labelled:22 by hand + 0 guessed |
| agbengaly | labelled:0 by hand + 7 guessed |
| agbenguiatcyr | cp:cp1251 |
| agcenturion | cp:cp1251 |
| aghelveticacyr | cp:cp1251 |
| aghelveticacyrroman | cp:cp1251 |
| aghlvcyrillic | cp:cp1251 |
| aglettericacondensed | cp:cp1251 |
| akarathiplain | padma:amudham |
| akporilingaraj | chain:akruti_sarala; labelled:7 by hand + 1 guessed |
| akporisarala | chain:akruti_sarala; labelled:7 by hand + 1 guessed |
| akporisaralabold | labelled:7 by hand + 1 guessed |
| akrutibngsharat | labelled:0 by hand + 6 guessed |
| akrutisarala | chain:akruti_sarala |
| alice5lao | labelled:0 by hand + 30 guessed |
| alsdirectmos | labelled:10 by hand + 0 guessed |
| amalee | chain:amalee |
| amritlipi | padma:drchatr0 |
| amruta | padma:amruta |
| amudham | padma:amudham |
| ancientsanskrit99 | labelled:49 by hand + 7 guessed |
| anmol | pun:anmol |
| anmollipi | pun:anmol |
| anupama | labelled:19 by hand + 1 guessed |
| anupamabold | labelled:19 by hand + 1 guessed |
| anupamamedium | labelled:19 by hand + 1 guessed |
| anusha | labelled:28 by hand + 3 guessed |
| applecardsameer2 | ml:mlttdevika |
| applecardsameer4 | padma:mlttkarthika |
| aprant | chain:aprant |
| apscdvprakash | labelled:0 by hand + 35 guessed |
| apsdvprakashbold | padma:millenniumvarun |
| apsdvprakashnormal | padma:millenniumvarun |
| arap002 | preeti:preeti |
| arap009 | labelled:0 by hand + 3 guessed |
| arap100bold | preeti:preeti |
| arialam | labelled:0 by hand + 13 guessed |
| arialarmenian | labelled:0 by hand + 22 guessed |
| arialarmenianls | labelled:0 by hand + 15 guessed |
| arialcyr | cp:cp1251 |
| ariallatarm | labelled:0 by hand + 31 guessed |
| ariallatrus | labelled:0 by hand + 10 guessed |
| arjun | padma:krutidev010 |
| arjuntwo | padma:gopika |
| arjunwide | padma:krutidev010 |
| artfuturh | labelled:0 by hand + 54 guessed |
| artfuturhextra | labelled:0 by hand + 45 guessed |
| aryan2 | labelled:24 by hand + 4 guessed |
| aryan2bold | labelled:24 by hand + 4 guessed |
| asees | pun:asees |
| ashiris | cp:cp1255 |
| asttbidisha | padma:dvttganesh |
| atampargas | labelled:12 by hand + 0 guessed |
| atampargasextra | pun:anmol; labelled:1 by hand + 0 guessed |
| atampargasextrablack | labelled:1 by hand + 0 guessed |
| au | padma:au |
| austincyrroman | cp:cp1251 |
| avaza | labelled:6 by hand + 0 guessed |
| avazamtavruli | labelled:6 by hand + 0 guessed |
| awaze | pun:awaze |
| baamini | labelled:bamini |
| bahunbad | preeti:preeti |
| balticacyrillic | cp:cp1251 |
| bamini | labelled:0 by hand + 51 guessed |
| banderapro | cp:cp1251 |
| banglaakademi | labelled:0 by hand + 2 guessed |
| bbharatigopikatwo | labelled:0 by hand + 41 guessed |
| bbharatititletwo | labelled:0 by hand + 49 guessed |
| bhaskar | padma:bhaskar |
| bhaskar5 | padma:bhaskar |
| bhaskar6 | padma:bhaskar |
| bitmap3002 | labelled:0 by hand + 1 guessed |
| bmitra | labelled:0 by hand + 24 guessed |
| bnazi | labelled:9 by hand + 2 guessed |
| bnttdurga | labelled:0 by hand + 22 guessed |
| boyarskybolditalic00 | cp:cp1251 |
| brahma | labelled:5 by hand + 19 guessed |
| brhkannada | labelled:0 by hand + 42 guessed |
| brhkannadarn | labelled:0 by hand + 13 guessed |
| bsina | labelled:0 by hand + 14 guessed |
| btitr | labelled:0 by hand + 25 guessed |
| btraffic | labelled:0 by hand + 15 guessed |
| cfdinbook | labelled:0 by hand + 7 guessed |
| cflampoon | labelled:0 by hand + 44 guessed |
| cflampoondemi | labelled:0 by hand + 40 guessed |
| cfloremtextroman | labelled:0 by hand + 9 guessed |
| chanakya | padma:chanakya |
| chandrascript | labelled:28 by hand + 3 guessed |
| chatrik | pun:chatrik; labelled:12 by hand + 0 guessed |
| chatrikbold | labelled:12 by hand + 0 guessed |
| chatrikthick | pun:chatrik; labelled:12 by hand + 0 guessed |
| chelv | labelled:0 by hand + 46 guessed |
| chforeigner | cp:cp1251 |
| chfreeset | cp:cp1251 |
| chlazurski | labelled:0 by hand + 14 guessed |
| chmysl | cp:cp1251 |
| chopus | cp:cp1251 |
| chtimestype | cp:cp1251 |
| cirarial | labelled:0 by hand + 13 guessed |
| cirfuturisx | labelled:78 by hand + 0 guessed |
| cirfuturisxbold | labelled:78 by hand + 0 guessed |
| cirfuturisxcond | labelled:78 by hand + 0 guessed |
| cirhelv | labelled:0 by hand + 3 guessed |
| cirnewtonx | labelled:0 by hand + 10 guessed |
| cirtimes | labelled:0 by hand + 24 guessed |
| cvaakriti | preeti:preeti |
| cvganesh | preeti:preeti |
| cvtemeghna | labelled:0 by hand + 33 guessed |
| dallaktimenew | labelled:0 by hand + 8 guessed |
| dbbhaskar | padma:bhaskar |
| dbbhaskar6 | padma:bhaskar |
| deepboldaa | labelled:20 by hand + 13 guessed |
| deepnormalaa | labelled:12 by hand + 12 guessed |
| deepnormalitalica | labelled:0 by hand + 20 guessed |
| devlys010 | padma:krutidev010 |
| devnagarichanakyabolda | labelled:0 by hand + 4 guessed |
| dflisongltwinbf | labelled:11 by hand + 0 guessed |
| dflisongmdwinbf | labelled:14 by hand + 0 guessed |
| dlmanel | chain:dl_manel |
| dlparas | labelled:1 by hand + 13 guessed |
| drchatr0 | padma:drchatr0 |
| dvbttsurekh | labelled:0 by hand + 13 guessed |
| dvbwttsurekh | labelled:19 by hand + 39 guessed |
| dvbwttsurekhbold | labelled:19 by hand + 4 guessed |
| dvbwttsurekhen | labelled:15 by hand + 25 guessed |
| dvbwttyogesh | labelled:0 by hand + 37 guessed |
| dvbwttyogeshen | labelled:0 by hand + 27 guessed |
| dvdivya | labelled:0 by hand + 23 guessed |
| dvdivyae | labelled:0 by hand + 36 guessed |
| dvranjita | labelled:17 by hand + 0 guessed |
| dvranjitanormal | labelled:17 by hand + 0 guessed |
| dvttganesh | padma:dvttganesh |
| dvttganeshen | padma:dvttganeshen |
| dvttsurekh | padma:dvttsurekh |
| dvttsurekhen | padma:dvttsurekhen |
| dvttyogesh | padma:dvttyogesh |
| dvttyogeshen | padma:dvttyogeshen |
| dvwttganesh | padma:dvwttganesh |
| dvwttganeshen | padma:dvwttganeshen |
| dvwttsurekh | padma:dvwttsurekh |
| dvwttsurekhen | padma:dvwttsurekhen |
| dvwttyogesh | padma:dvwttyogesh |
| dvwttyogeshen | padma:dvwttyogeshen |
| eenadu | padma:eenadu |
| elangotmlpanchalinormal | padma:elangotmlpanchalinormal |
| ellenicmeta | labelled:0 by hand + 50 guessed |
| epatrika | padma:epatrika |
| europe | cp:cp1251 |
| europeext | cp:cp1251 |
| fagoprocond | labelled:0 by hand + 1 guessed |
| fk2mediuma | labelled:0 by hand + 23 guessed |
| fmababld | chain:dl_manel |
| fmabaya | chain:fm_abaya |
| fmabhaya | chain:fm_abaya |
| fmabhayax | chain:fm_abaya |
| fmbindumathi | chain:fm_abaya; labelled:1 by hand + 0 guessed |
| fmbindumathix | chain:fm_abaya; labelled:1 by hand + 0 guessed |
| fmemanee | chain:fm_abaya; labelled:1 by hand + 0 guessed |
| fmemaneex | chain:fm_abaya; labelled:1 by hand + 0 guessed |
| fmganganee | chain:fm_abaya; labelled:1 by hand + 0 guessed |
| fmganganeex | chain:dl_manel |
| fmlindulekha | ml:15.json |
| fmlindulekhabold | ml:15.json |
| fmlrevathi | ml:15.json |
| fmlrevathibold | ml:15.json |
| fmlttindulekha | labelled:0 by hand + 8 guessed |
| fmmalithi | chain:fm_abaya; labelled:1 by hand + 0 guessed |
| fmsamantha | chain:fm_abaya |
| fontasyhimali | padma:subak1 |
| fontasyhimalitt | preeti:preeti |
| fontasyhimalittnormal | preeti:pcsnepali |
| franklingothicheavyc | cp:cp1251 |
| freesetboldcyrillic | labelled:13 by hand + 0 guessed |
| fzltskgbk10 | labelled:11 by hand + 0 guessed |
| fzxh1kgbk10 | labelled:0 by hand + 1 guessed |
| ganesh | preeti:preeti; labelled:11 by hand + 19 guessed |
| ganeshp | padma:aabpbengalix |
| ganess | preeti:preeti |
| garamondctt | cp:cp1251 |
| garamondnarrowctt | cp:cp1251 |
| gazetasansserifa | cp:cp1251 |
| geetanjali | geet:; labelled:26 by hand + 4 guessed |
| geetanjalibold | labelled:26 by hand + 4 guessed |
| geetanjalilight | geet:; labelled:26 by hand + 4 guessed |
| geetanjalilightitalic | labelled:26 by hand + 4 guessed |
| geetanjalip | padma:aabpbengali |
| geez1 | labelled:0 by hand + 55 guessed |
| geokolkheti | labelled:0 by hand + 15 guessed |
| gesstwo | labelled:0 by hand + 21 guessed |
| gillsansell | labelled:0 by hand + 34 guessed |
| gistmlttashtamudi | ml:14.json |
| gistmlttaswathi | ml:14.json |
| gistmlttkarthika | ml:7.json |
| gistmlttmalavika | ml:4.json |
| gistmlttrevathi | ml:7.json |
| gjbttkrishna | labelled:0 by hand + 37 guessed |
| gopika | padma:gopika |
| gopikatwo | padma:gopika |
| grigolia | map:georgian; labelled:6 by hand + 0 guessed |
| groteskitv | labelled:0 by hand + 24 guessed |
| gurbanilipi | pun:gurbani_lipi |
| habbakhatoon | labelled:0 by hand + 12 guessed |
| haha | labelled:0 by hand + 9 guessed |
| helen | cp:cp1251 |
| helios | cp:cp1251 |
| hellastimes | cp:cp1253 |
| helveticaag | cp:cp1251 |
| helveticacyrillic | labelled:0 by hand + 60 guessed |
| hemawathy | labelled:0 by hand + 35 guessed |
| heungkukseedl | labelled:10 by hand + 0 guessed |
| himal | preeti:preeti |
| himalaya | preeti:preeti |
| himalayabold | preeti:preeti |
| himalb | preeti:sagarmatha |
| himalbold | preeti:preeti |
| himall | preeti:sagarmatha |
| himallbold | preeti:preeti |
| himalli | preeti:preeti |
| himchuli | preeti:preeti |
| htchanakya | padma:htchanakya |
| informctt | cp:cp1251 |
| jagran | padma:jagran |
| journrb | labelled:0 by hand + 58 guessed |
| joy | pun:joy |
| jyothi | labelled:28 by hand + 3 guessed |
| kabelctt | labelled:0 by hand + 24 guessed |
| kabelcttbook | cp:cp1251 |
| kalakaumudi | padma:kalakaumudi |
| kambar | labelled:0 by hand + 12 guessed |
| kantipur | preeti:preeti |
| kautilya | labelled:15 by hand + 8 guessed |
| kautilyabold | labelled:15 by hand + 0 guessed |
| khaki | preeti:preeti |
| khmeroskhauto | labelled:0 by hand + 1 guessed |
| kinnari | labelled:77 by hand + 4 guessed |
| kiran | padma:kiran |
| kk | preeti:preeti |
| knwttnandi | padma:knwttnandi |
| kpfuriososans | labelled:33 by hand + 0 guessed |
| kpfuriososansregular | labelled:33 by hand + 0 guessed |
| kranthi | labelled:28 by hand + 3 guessed |
| krutidev010 | padma:krutidev010 |
| krutidev012 | padma:krutidev010 |
| krutidev012italic | padma:krutidev010 |
| krutidev014 | padma:krutidev010 |
| krutidev016 | padma:krutidev010 |
| krutidev050 | padma:krutidev010 |
| krutidev055 | padma:krutidev010 |
| kudriashov | cp:cp1251 |
| kumudam | padma:kumudam |
| kyrghyztimes | labelled:0 by hand + 64 guessed |
| limonr1 | labelled:0 by hand + 29 guessed |
| limonr2 | labelled:0 by hand + 23 guessed |
| limons1 | labelled:0 by hand + 34 guessed |
| litmtavr | labelled:0 by hand + 5 guessed |
| litmtavrps | labelled:6 by hand + 0 guessed |
| litnusx | map:georgian; labelled:6 by hand + 0 guessed |
| lmgarun | labelled:77 by hand + 6 guessed |
| lmgarunbold | labelled:77 by hand + 3 guessed |
| lmgrupen | labelled:77 by hand + 8 guessed |
| lmgrupenbold | labelled:77 by hand + 3 guessed |
| maccswiss | labelled:78 by hand + 0 guessed |
| macedonianhelv | labelled:78 by hand + 0 guessed |
| makalbertus | cp:cp1251 |
| makforeigner | cp:cp1251 |
| makfuturis | cp:cp1251 |
| maktahoma | labelled:0 by hand + 37 guessed |
| manjushabold | padma:manjushabold |
| manjushamedium | padma:manjushamedium |
| manorama | padma:manorama |
| mantova | labelled:0 by hand + 9 guessed |
| marmith0 | padma:marmith0 |
| matweb | padma:matweb |
| metrix1 | map:wininnwa; labelled:8 by hand + 1 guessed |
| mgcartoon | cp:cp1253 |
| mhelv | labelled:0 by hand + 44 guessed |
| millenniumvarun | padma:millenniumvarun |
| millenniumvarunfx | padma:millenniumvarunfx |
| millenniumvarunweb | padma:millenniumvarunweb |
| miniongreekng | labelled:0 by hand + 45 guessed |
| misupun2000 | labelled:0 by hand + 14 guessed |
| mkhelvarmenian | labelled:0 by hand + 15 guessed |
| mlaathira | ml:2.json |
| mlambili | ml:2.json |
| mlanakha | ml:2.json |
| mlanjali | ml:2.json |
| mlaparna | ml:2.json |
| mlashtamudi | ml:2.json |
| mlaswathi | ml:3.json |
| mlatchu | ml:2.json |
| mlayilyam | ml:2.json |
| mlbambilibold | ml:5.json |
| mlbambilibolditalic | ml:0.json |
| mlbambiliitalic | ml:0.json |
| mlbambilinormal | ml:0.json |
| mlbaswathi | ml:0.json |
| mlbeckal | ml:2.json |
| mlbhavana | ml:2.json |
| mlbindulekhabold | ml:6.json |
| mlbindulekhabolditalic | ml:6.json |
| mlbindulekhaitalic | ml:0.json |
| mlbindulekhanormal | ml:0.json |
| mlbkarthika | ml:0.json |
| mlbrevathi | ml:0.json |
| mlbttambilibolditalic | ml:18.json |
| mlbttambiliitalic | ml:5.json |
| mlbttambilinormal | ml:5.json |
| mlbttaswathi | ml:5.json |
| mlbttindulekha | ml:5.json |
| mlbttkarthika | ml:5.json |
| mlbttrevathibold | ml:5.json |
| mlbttrevathibolditalic | ml:9.json |
| mlbttrevathiitalic | ml:5.json |
| mlbttrevathinormal | ml:5.json |
| mlbwttrevathi | padma:mlbwttrevathi |
| mlchandrika | ml:2.json |
| mlchithira | ml:2.json |
| mldevika | ml:2.json |
| mlgauri | ml:2.json |
| mlgauriheavy | ml:2.json |
| mlgeethika | ml:2.json |
| mlgopika | ml:2.json |
| mlguruvayur | ml:2.json |
| mlindulekha | ml:2.json |
| mljaya | ml:3.json |
| mljyothy | ml:2.json |
| mljyotsna | ml:2.json |
| mlkala | ml:2.json |
| mlkamini | ml:2.json |
| mlkanika | ml:2.json |
| mlkarthika | ml:2.json |
| mlkaumudi | ml:2.json |
| mlkeerthi | ml:2.json |
| mlkvrimasssemi | padma:mlwttrevathi |
| mlleela | ml:2.json |
| mlleelaheavy | ml:2.json |
| mlmadhavi | ml:2.json |
| mlmalavika | ml:2.json |
| mlmangala | ml:2.json |
| mlmayoori | ml:15.json |
| mlnalini | ml:2.json |
| mlnandini | ml:2.json |
| mlnanditha | ml:2.json |
| mlnarmada | ml:2.json |
| mlnila | ml:2.json |
| mlonam | ml:2.json |
| mlperiyar | ml:2.json |
| mlpooram | ml:2.json |
| mlpoornima | ml:2.json |
| mlravivarmabold | ml:2.json |
| mlravivarmabolditalic | ml:2.json |
| mlravivarmaitalic | ml:2.json |
| mlravivarmanormal | ml:17.json |
| mlrevathi | ml:2.json |
| mlrohini | ml:2.json |
| mlsabari | ml:2.json |
| mlsankara | ml:2.json |
| mlsarada | ml:2.json |
| mlsruthy | ml:2.json |
| mlsugatha | ml:2.json |
| mlsuparna | ml:2.json |
| mlsuryabold | ml:2.json |
| mlsuryanormal | ml:13.json |
| mlswathy | ml:2.json |
| mlthakazhi | ml:2.json |
| mltheyyam | ml:2.json |
| mlthiruvathira | ml:2.json |
| mlthunchan | ml:2.json |
| mlttaathira | ml:1.json |
| mlttambili | ml:1.json |
| mlttanakha | ml:1.json |
| mlttanjali | ml:1.json |
| mlttaparna | ml:1.json |
| mlttashtamudi | ml:1.json |
| mlttaswathi | ml:11.json |
| mlttatchu | ml:1.json |
| mlttayilyam | ml:1.json |
| mlttbeckal | ml:1.json |
| mlttbhavana | ml:1.json |
| mlttchandrika | ml:1.json |
| mlttchithira | ml:1.json |
| mlttdevika | ml:1.json |
| mlttgauri | ml:1.json |
| mlttgauriheavy | ml:1.json |
| mlttgeethika | ml:1.json |
| mlttgopika | ml:1.json |
| mlttguruvayur | ml:1.json |
| mlttindulekha | ml:1.json |
| mlttjaya | ml:11.json |
| mlttjyothy | ml:1.json |
| mlttjyotsnabold | ml:1.json |
| mlttjyotsnabolditalic | ml:12.json |
| mlttkala | ml:1.json |
| mlttkamini | ml:1.json |
| mlttkanika | ml:1.json |
| mlttkarthika | padma:mlttkarthika; ml:1.json |
| mlttkaumudi | ml:1.json |
| mlttkeerthi | ml:1.json |
| mlttleela | ml:1.json |
| mlttleelaheavy | ml:1.json |
| mlttmadhavi | ml:1.json |
| mlttmalavika | ml:1.json |
| mlttmangala | ml:1.json |
| mlttmayoori | ml:16.json |
| mlttnalini | ml:1.json |
| mlttnandini | ml:1.json |
| mlttnanditha | ml:1.json |
| mlttnarmada | ml:1.json |
| mlttnila | ml:1.json |
| mlttonam | ml:1.json |
| mlttperiyar | ml:1.json |
| mlttpooram | ml:1.json |
| mlttpoornima | ml:1.json |
| mlttravivarmabold | ml:1.json |
| mlttravivarmabolditalic | ml:1.json |
| mlttravivarmaitalic | ml:12.json |
| mlttravivarmanormal | ml:8.json |
| mlttrevathi | ml:1.json |
| mlttrohini | ml:1.json |
| mlttsabari | ml:1.json |
| mlttsankara | ml:1.json |
| mlttsaradabold | ml:1.json |
| mlttsaradanormal | ml:10.json |
| mlttsruthy | ml:1.json |
| mlttsugatha | ml:1.json |
| mlttsuparna | ml:1.json |
| mlttsuryabold | ml:1.json |
| mlttsuryanormal | ml:12.json |
| mlttswathy | ml:1.json |
| mlttthakazhi | ml:1.json |
| mltttheyyam | ml:1.json |
| mlttthiruvathira | ml:1.json |
| mlttthunchan | ml:1.json |
| mlttvaisali | ml:1.json |
| mlttvarsha | ml:1.json |
| mlttveena | ml:1.json |
| mlttveenaheavy | ml:1.json |
| mlttvinay | ml:1.json |
| mlttvisakham | ml:1.json |
| mlttvishu | ml:1.json |
| mlttyashasri | ml:1.json |
| mlvaisali | ml:2.json |
| mlvarsha | ml:2.json |
| mlveena | ml:2.json |
| mlveenaheavy | ml:2.json |
| mlvinay | ml:2.json |
| mlvisakham | ml:2.json |
| mlvishu | ml:2.json |
| mlwttrevathi | padma:mlwttrevathi |
| mlyashasri | ml:2.json |
| mogujournal | cp:cp1251 |
| moguljournal | cp:cp1251; labelled:2 by hand + 0 guessed |
| monfnt28 | cp:cp1251 |
| monocondensedc | cp:cp1251 |
| mtsymbol | labelled:0 by hand + 14 guessed |
| nagarik | preeti:preeti |
| nagarikbold | preeti:preeti |
| nanummyeongjootf | labelled:48 by hand + 0 guessed |
| narkistam | labelled:0 by hand + 32 guessed |
| nayanepal | preeti:preeti |
| ncmani | padma:amudham |
| ncpapa | padma:amudham |
| ncthevan | padma:amudham |
| nctsunami10 | padma:amudham |
| newtonctt | cp:cp1251 |
| newtonxctt | cp:cp1251 |
| nhigh | preeti:preeti |
| nkayvanfont | labelled:0 by hand + 14 guessed |
| nokshistandard | labelled:0 by hand + 39 guessed |
| noorbolda | pun:anmol; labelled:12 by hand + 0 guessed |
| nooric | labelled:2 by hand + 15 guessed |
| nooricbold | labelled:2 by hand + 15 guessed |
| noorin01 | labelled:0 by hand + 18 guessed |
| noorin04 | labelled:0 by hand + 2 guessed |
| noorin05 | labelled:0 by hand + 10 guessed |
| noorin07 | labelled:0 by hand + 4 guessed |
| noorin08 | labelled:0 by hand + 2 guessed |
| noorin10 | labelled:0 by hand + 2 guessed |
| noorin11 | labelled:0 by hand + 2 guessed |
| noorin12 | labelled:0 by hand + 1 guessed |
| noorin16 | labelled:0 by hand + 3 guessed |
| noorin19 | labelled:0 by hand + 2 guessed |
| noorin20 | labelled:0 by hand + 1 guessed |
| noorin24 | labelled:0 by hand + 1 guessed |
| noorin44 | labelled:0 by hand + 1 guessed |
| noorin48 | labelled:0 by hand + 4 guessed |
| noorin49 | labelled:0 by hand + 1 guessed |
| noorin50 | labelled:0 by hand + 3 guessed |
| noorin51 | labelled:0 by hand + 2 guessed |
| noorin52 | labelled:0 by hand + 2 guessed |
| noorin56 | labelled:0 by hand + 1 guessed |
| noorin57 | labelled:0 by hand + 2 guessed |
| noorin61 | labelled:0 by hand + 2 guessed |
| noorin63 | labelled:0 by hand + 19 guessed |
| noorin68 | labelled:0 by hand + 2 guessed |
| noorin69 | labelled:0 by hand + 2 guessed |
| noorin83 | labelled:0 by hand + 3 guessed |
| noornormala | pun:anmol; labelled:12 by hand + 0 guessed |
| noornormalitalicaa | pun:anmol |
| notosansbengali | labelled:0 by hand + 1 guessed |
| nsarafont | labelled:0 by hand + 21 guessed |
| nshree | preeti:preeti |
| orient | cp:cp1251 |
| orttsarala | chain:orttsarala |
| pallavi | priya:; labelled:28 by hand + 3 guessed |
| pallavibold | labelled:28 by hand + 3 guessed |
| pallaviboldwebfont | padma:pallaviboldwebfont |
| panchami | padma:panchami |
| parsekcyrillic | cp:cp1251 |
| pcsnepali | preeti:preeti |
| peterburg | labelled:0 by hand + 10 guessed |
| pingfangtc | labelled:31 by hand + 0 guessed |
| pingfangtcregular | labelled:31 by hand + 0 guessed |
| pinny02 | map:wininnwa; labelled:8 by hand + 1 guessed |
| pmltkairali | padma:pmltkairali |
| posterizerkg | cp:cp1251 |
| prabhava | labelled:24 by hand + 54 guessed |
| pragathi | labelled:18 by hand + 1 guessed |
| pragmaticakmm | cp:cp1251 |
| prajasakthininteen | priya:; labelled:28 by hand + 3 guessed |
| preeti | preeti:preeti |
| priyaanka | priya:; labelled:28 by hand + 3 guessed |
| priyaankabold | labelled:28 by hand + 3 guessed |
| priyaankaboldwebfont | padma:priyaankaboldwebfont |
| pslmethinee | labelled:0 by hand + 43 guessed |
| ptnarunima | labelled:0 by hand + 30 guessed |
| raj10 | labelled:0 by hand + 49 guessed |
| rajexpress | padma:bhaskar |
| rajexpress2 | labelled:0 by hand + 4 guessed |
| ramanabrush | labelled:28 by hand + 6 guessed |
| ramataviv | cp:cp1255; labelled:12 by hand + 0 guessed |
| ramatgan | cp:cp1255; labelled:12 by hand + 0 guessed |
| rodchenkoc | cp:cp1251 |
| rohini | priya:; labelled:28 by hand + 3 guessed |
| sagarmatha | preeti:preeti |
| sarover | labelled:33 by hand + 3 guessed |
| satluj | pun:satluj; labelled:12 by hand + 0 guessed |
| satlujbold | labelled:12 by hand + 0 guessed |
| satyajitnormal0 | labelled:0 by hand + 36 guessed |
| saysettha2000 | labelled:0 by hand + 36 guessed |
| schoolbookalx | cp:cp1251 |
| sdgyeokdongg2ttf05bd | labelled:13 by hand + 0 guessed |
| sftt0900 | labelled:0 by hand + 7 guessed |
| shantipur | preeti:preeti |
| shivaji01 | padma:shivaji01 |
| shivaji02 | padma:shivaji02 |
| shivaji05 | padma:shivaji05 |
| shree0908w | padma:shree0908w |
| shreedev0714 | padma:shreedev0714 |
| shreekan0850 | padma:shreekan0850 |
| shreekan0850w | padma:shreekan0850w |
| shreekan70853 | padma:shreekan0850 |
| shreelipiodia | chain:shreelipi_odia |
| shreepud77bl | padma:shreepud77bl |
| shreepud77nl | padma:shreepud77nl |
| shreepud77nw | padma:shreepud77nw |
| shreepudhari | padma:shreepudhari |
| shreetam0802 | padma:shreetam0802 |
| shreetel0900 | padma:shreetel0900 |
| shreetel0902 | padma:shreetel0902 |
| shreetelasmitha1642 | labelled:20 by hand + 10 guessed |
| shruti | labelled:16 by hand + 3 guessed |
| shrutibold | labelled:16 by hand + 3 guessed |
| shusha | padma:shusha |
| shusha02 | padma:shusha02 |
| shusha05 | padma:shusha05 |
| simplex | labelled:9 by hand + 1 guessed |
| simplifiedarabic | labelled:0 by hand + 8 guessed |
| sinhasamadi2012 | chain:fm_abaya; labelled:1 by hand + 0 guessed |
| smgopikatwo | padma:gopika |
| smgopikatwobold | padma:gopika |
| softtruetype003 | labelled:0 by hand + 16 guessed |
| stmbatarjun | labelled:0 by hand + 33 guessed |
| stmbnparjun | labelled:0 by hand + 57 guessed |
| subak1 | padma:subak1 |
| suchithra | labelled:0 by hand + 2 guessed |
| sujatha | labelled:0 by hand + 9 guessed |
| sumodacharya | preeti:preeti |
| supriya | labelled:8 by hand + 7 guessed |
| suritln | padma:suritln |
| tahomacr | labelled:0 by hand + 57 guessed |
| tamlfskamban | padma:tamlfskamban |
| tamtamil197 | labelled:0 by hand + 15 guessed |
| tauelangoabirami | labelled:55 by hand + 0 guessed |
| taurusheavy | labelled:0 by hand + 4 guessed |
| tcrcyoutso | tbl:TCRCBodYig2Uni.tbl |
| telugufont | padma:telugufont |
| telugulipi | padma:telugulipi |
| texdvng10 | labelled:0 by hand + 43 guessed |
| tharmini | padma:amudham |
| thibus02s | labelled:0 by hand + 38 guessed |
| thibus02stru | labelled:0 by hand + 45 guessed |
| thoolika | padma:thoolika |
| tibetanchogyal | map:tibetan_chogyal |
| tikkana | padma:tikkana |
| timesarmenian | labelled:0 by hand + 28 guessed |
| titletwo | padma:gopika |
| tlgmith0 | padma:tlgmith0 |
| tltthemalatha | padma:tltthemalatha |
| tlwtthemalatha | padma:tlwtthemalatha |
| trincoplain | padma:amudham |
| tscaandaal | padma:tscaandaal |
| tscaparanarpdf | padma:tscaparanarpdf |
| tscavarangal | padma:tscavarangal |
| tscavarangalfxd | padma:tscavarangalfxd |
| tsccomic | padma:tsccomic |
| tscjanani | padma:tscjanani |
| tsckannadaasan | padma:tsckannadaasan |
| tsckomathi | padma:tsckomathi |
| tscmylai | padma:tscmylai |
| tscnattai | padma:tscnattai |
| tscparanar | padma:tscparanar |
| tscparanarpdf | padma:tscparanarpdf |
| tscparanbold | padma:tscparanbold |
| tscsri | padma:tscsri |
| tscthunaivan | padma:tscthunaivan |
| tsctimes | padma:tsctimes |
| tt1215o00 | labelled:78 by hand + 0 guessed |
| tt130o00 | labelled:0 by hand + 28 guessed |
| tt139do00 | pun:satluj |
| tt13a0o00 | labelled:0 by hand + 12 guessed |
| tt1699o00 | cp:cp1251 |
| tt169fo00 | cp:cp1251 |
| tt16a5o00 | cp:cp1251 |
| tt228c2o00 | priya:priya |
| tt22902o00 | priya:priya |
| tt22942o00 | priya:priya |
| tt22982o00 | priya:priya |
| tt229c2o00 | priya:priya |
| tt22a42o00 | priya:priya |
| tt22ec2o00 | priya:priya |
| tt231c2o00 | priya:priya |
| tt23602o00 | priya:priya |
| tt237c2o00 | priya:priya |
| tt23ec2o00 | priya:priya |
| tt2ee9o00 | labelled:78 by hand + 0 guessed |
| tt3b9o00 | cp:cp1251 |
| tt3bdo00 | cp:cp1251 |
| tt3e1o00 | labelled:78 by hand + 0 guessed |
| tt67eo00 | labelled:78 by hand + 0 guessed |
| tt9ao00 | labelled:0 by hand + 14 guessed |
| ttad3o00 | padma:shreedev0714 |
| ttaeaoi00 | padma:subak1 |
| ttbc4ec9a8t00 | labelled:0 by hand + 8 guessed |
| ttcbeo00 | labelled:78 by hand + 0 guessed |
| ttcceo00 | labelled:78 by hand + 0 guessed |
| ttcdbo00 | labelled:0 by hand + 18 guessed |
| tte29520e8t00 | padma:millenniumvarunweb |
| tte2969a88t00 | labelled:0 by hand + 34 guessed |
| tte81e74f8o00 | padma:subak1 |
| tte81f64c8o00 | padma:subak1 |
| ubbaskerville | labelled:15 by hand + 0 guessed |
| ubbaskervillebold | labelled:15 by hand + 0 guessed |
| ukrainianlazurski | labelled:0 by hand + 23 guessed |
| vaartha | padma:vaartha |
| vaarthatext | padma:vaarthatext |
| vakil01 | padma:vakil01 |
| vakil02 | padma:vakil02 |
| vakil05 | padma:vakil05 |
| vanavilavvaiyar | padma:amudham |
| vasantha | labelled:0 by hand + 10 guessed |
| vbadr | labelled:0 by hand + 22 guessed |
| vg2000main | labelled:57 by hand + 25 guessed |
| vg2000title | labelled:57 by hand + 5 guessed |
| vg2000titlenormal | labelled:57 by hand + 5 guessed |
| vikaas | priya:; labelled:28 by hand + 3 guessed |
| vikaaswebfont | padma:vikaaswebfont |
| vikatantam | padma:vikatantam |
| vilna | cp:cp1255 |
| vyaghout | labelled:0 by hand + 22 guessed |
| walkmanchanakya902 | padma:krutidev010 |
| winkalaw | map:wininnwa; labelled:8 by hand + 1 guessed |
| winresearcher | map:wininnwa |
| x6cc69014 | padma:mlttkarthika |
| yagut | labelled:0 by hand + 17 guessed |
| zr71tmp | labelled:0 by hand + 19 guessed |
