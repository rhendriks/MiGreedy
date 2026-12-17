# Operator code rules

Specific rules for operators that generic rules misinterpreted.
Ambiguity is unavoidable, this file ensures correct mappings when the rules misclassify locations.

## Format

One `##` section per operator. Under it:

- an `IPs:` line listing the IP addresses/prefixes of the operator's service, and/or a `Labels:` line,
- an optional `Source:` line,
- a table with columns `code`, `city`, `country`, and optionally `lat` and `lon`. The coordinates are for a place
  that is not in the cities dataset (a town below the minimum population); without them the city is looked up.

## CZ.NIC

**IPs:** 194.0.12.1, 194.0.13.1, 194.0.14.1, 193.29.206.1, 2001:678:f::1, 2001:678:10::1, 2001:678:11::1, 2001:678:1::1
**Labels:** *.nic.cz

The addresses of `a`, `b`, `c` and `d.ns.nic.cz`.

**Source:** NSIDs (`dns-<code>-NN.nic.cz`) checked against stats.nic.cz/dashboard/en/Traffic.html, 2026-10-19.

| code      | city      | country |
|-----------|-----------|---------|
| cra       | Prague    | CZ      |
| icann     | Ashburn   | US      |
| lag       | Los Angeles | US      |
| chile     | Santiago  | CL      |
| cosmonova | Kyiv      | UA      |
| nsw       | Sydney    | AU      |
| sixusa    | Seattle   | US      |

## RcodeZero DNS (r.ns.at)

**IPs:** 194.0.25.10, 2001:678:20::10
**Labels:** tld-all-*, reg-*, *.rcode0.net

**Source:** the operator, 2026-10-20:
three letter codes based on city names that the rules misinterpret as IATA codes (`tld-all-<code>N`).
Location list at https://www.rcodezero.at/solutions/tld#anycast

| code | city                        | country |
|------|-----------------------------|---------|
| ams  | Amsterdam                   | NL      |
| amx  | Amsterdam                   | NL      |
| atl  | Atlanta                     | US      |
| ber  | Berlin                      | DE      |
| blr  | Bengaluru                   | IN      |
| bru  | Brussels                    | BE      |
| buc  | Bucharest                   | RO      |
| bud  | Budapest                    | HU      |
| chi  | Chicago                     | US      |
| dal  | Dallas                      | US      |
| dbx  | Dubai                       | AE      |
| dfw  | Dallas                      | US      |
| dub  | Dublin                      | IE      |
| fam  | Frankfurt am Main           | DE      |
| ffm  | Frankfurt am Main           | DE      |
| gnf  | Geneve                      | CH      |
| ham  | Hamburg                     | DE      |
| hkg  | Hong Kong                   | HK      |
| hnn  | Hong Kong                   | HK      |
| hon  | Hong Kong                   | HK      |
| jnb  | Johannesburg                | ZA      |
| joh  | Johannesburg                | ZA      |
| klu  | Klagenfurt am Woerthersee   | AT      |
| lax  | Los Angeles                 | US      |
| lga  | New York City               | US      |
| lhr  | London                      | GB      |
| lis  | Lisbon                      | PT      |
| lju  | Ljubljana                   | SI      |
| lon  | London                      | GB      |
| lux  | Luxembourg                  | LU      |
| mad  | Madrid                      | ES      |
| mel  | Melbourne                   | AU      |
| mia  | Miami                       | US      |
| mil  | Milan                       | IT      |
| mmi  | Miami                       | US      |
| mrs  | Marseille                   | FR      |
| mum  | Mumbai                      | IN      |
| nwr  | Newark                      | US      |
| ord  | Chicago                     | US      |
| par  | Paris                       | FR      |
| prs  | Paris                       | FR      |
| rey  | Reykjavik                   | IS      |
| rig  | Riga                        | LV      |
| rix  | Feldkirch                   | AT      |
| san  | Sandefjord                  | NO      |
| sao  | Sao Paulo                   | BR      |
| sbg  | Salzburg                    | AT      |
| sea  | Seattle                     | US      |
| sgp  | Singapore                   | SG      |
| sin  | Singapore                   | SG      |
| sng  | Singapore                   | SG      |
| sof  | Sofia                       | BG      |
| spl  | Sao Paulo                   | BR      |
| spo  | Sao Paulo                   | BR      |
| stl  | Seattle                     | US      |
| sto  | Stockholm                   | SE      |
| svl  | San Jose                    | US      |
| syy  | Sydney                      | AU      |
| tam  | Tampere                     | FI      |
| tky  | Tokyo                       | JP      |
| tlv  | Tel Aviv                    | IL      |
| tnt  | Toronto                     | CA      |
| tor  | Toronto                     | CA      |
| tyo  | Tokyo                       | JP      |
| vie  | Vienna                      | AT      |
| vnn  | Vienna                      | AT      |
| waw  | Warsaw                      | PL      |
| wie  | Vienna                      | AT      |
| zch  | Zuerich                     | CH      |

## K-root (RIPE NCC)

**IPs:** 193.0.14.129, 2001:7fd::1
**Labels:** *.k.ripe.net, *.authdns.ripe.net

The addresses of `k.root-servers.net`. Labels are `nsN.<country>-<code>.k.ripe.net`.

**Source:** RIPE NCC K-root node list (https://www.ripe.net/analyse/dns/k-root/,
data at https://hosted-dns.ripe.net/leaflet-data.json?kroot=1), 2026-12-14.
`it-ota` and `us-bzo` are unknown and left out.
Other missing codes are resolved naturally.

| code | city           | country |
|------|----------------|---------|
| abo  | Abovyan        | AM      |
| amh  | Manama         | BH      |
| ast  | Astana         | KZ      |
| cal  | Calgary        | CA      |
| cbr  | Castelo Branco | PT      |
| dep  | Depok          | ID      |
| fkt  | Feldkirch      | AT      |
| ggz  | Guangzhou      | CN      |
| gdy  | Gdynia         | PL      |
| gya  | Guiyang        | CN      |
| izm  | Izmir          | TR      |
| lio  | Lyon           | FR      |
| lvv  | Lviv           | UA      |
| mai  | Mangaluru      | IN      |
| mtr  | Montreal       | CA      |
| pcz  | Piacenza       | IT      |
| rey  | Reykjavik      | IS      |
| sak  | Saskatoon      | CA      |
| thi  | Thimphu        | BT      |
| van  | Vancouver      | CA      |

## D-root (University of Maryland)

**IPs:** 199.7.91.13, 2001:500:2d::d
**Labels:** *.droot.maxgigapop.net

The addresses of `d.root-servers.net` (announced by AS10886). Labels are `<code>N.droot.maxgigapop.net`.

**Source:** D-root's own four-letter site codes: two letters for the city and two for the country
or US state (`chil` is Chicago, IL).
Matched to the D-root sites listed by root-servers.org (https://root-servers.org)
Unknowns: `avch`, `slmo`, `beor`, `mgal` and `poar`
Other missing codes are resolved naturally.

| code | city                       | country | lat      | lon       |
|------|----------------------------|---------|----------|-----------|
| abva | Ashburn                    | US      |          |           |
| qtmx | Queretaro                  | MX      | 20.5888  | -100.3899 |
| acgh | Accra                      | GH      |          |           |
| ajci | Abidjan                    | CI      |          |           |
| aknz | Auckland                   | NZ      |          |           |
| amnl | Amsterdam                  | NL      |          |           |
| aqjo | Aqaba                      | JO      |          |           |
| aspy | Asuncion                   | PY      |          |           |
| atga | Atlanta                    | US      |          |           |
| atgr | Athens                     | GR      |          |           |
| aunz | Auckland                   | NZ      |          |           |
| bain | Bengaluru                  | IN      |          |           |
| bbca | Burbank                    | US      |          |           |
| bces | Barcelona                  | ES      |          |           |
| bdiq | Baghdad                    | IQ      |          |           |
| bede | Berlin                     | DE      |          |           |
| bgme | Bangor                     | US      |          |           |
| bgrs | Belgrade                   | RS      |          |           |
| bkkg | Bishkek                    | KG      |          |           |
| bkth | Bangkok                    | TH      |          |           |
| bmmd | Baltimore                  | US      |          |           |
| boco | Bogota                     | CO      |          |           |
| bphu | Budapest                   | HU      |          |           |
| brbe | Brussels                   | BE      |          |           |
| brde | Berlin                     | DE      |          |           |
| brro | Bucharest                  | RO      |          |           |
| bssk | Bratislava                 | SK      |          |           |
| buar | Buenos Aires               | AR      |          |           |
| bvcg | Brazzaville                | CG      |          |           |
| bvma | Beverly                    | US      |          |           |
| cepy | Ciudad del Este            | PY      |          |           |
| cgca | Calgary                    | CA      |          |           |
| chil | Chicago                    | US      |          |           |
| chin | Chennai                    | IN      |          |           |
| chmd | Chisinau                   | MD      |          |           |
| cloh | Columbus                   | US      |          |           |
| cpmd | College Park               | US      |          |           |
| ctza | Cape Town                  | ZA      |          |           |
| datx | Dallas                     | US      |          |           |
| dbae | Dubai                      | AE      |          |           |
| dbza | Durban                     | ZA      |          |           |
| deco | Denver                     | US      |          |           |
| dftx | Dallas                     | US      |          |           |
| dhbd | Dhaka                      | BD      |          |           |
| dhin | Delhi                      | IN      |          |           |
| dkbd | Dhaka                      | BD      |          |           |
| dmde | Dortmund                   | DE      |          |           |
| dpia | Davenport                  | US      |          |           |
| drde | Dresden                    | DE      |          |           |
| dstz | Dar es Salaam              | TZ      |          |           |
| dtmi | Detroit                    | US      |          |           |
| ebuk | Edinburgh                  | GB      |          |           |
| ffde | Frankfurt am Main          | DE      |          |           |
| frde | Frankfurt am Main          | DE      |          |           |
| gcgt | Guatemala City             | GT      |          |           |
| gqec | Guayaquil                  | EC      |          |           |
| gqza | Gqeberha                   | ZA      |          |           |
| gugt | Guatemala City             | GT      |          |           |
| gvch | Geneve                     | CH      |          |           |
| hbde | Hamburg                    | DE      |          |           |
| hfca | Halifax                    | CA      |          |           |
| hkcn | Hong Kong                  | HK      |          |           |
| hocn | Hong Kong                  | HK      |          |           |
| hrzw | Harare                     | ZW      |          |           |
| inin | Indianapolis               | US      |          |           |
| istr | Istanbul                   | TR      |          |           |
| jaid | Jakarta                    | ID      |          |           |
| jbmy | Johor Bahru                | MY      |          |           |
| jbsa | Johannesburg               | ZA      |          |           |
| jkid | Jakarta                    | ID      |          |           |
| joza | Johannesburg               | ZA      |          |           |
| jtid | Jakarta                    | ID      |          |           |
| jvfl | Jacksonville               | US      |          |           |
| kcrw | Kigali                     | RW      |          |           |
| kfat | Klagenfurt am Woerthersee  | AT      |          |           |
| kijm | Kingston                   | JM      |          |           |
| kmnp | Kathmandu                  | NP      |          |           |
| kumy | Kuala Lumpur               | MY      |          |           |
| laca | Los Angeles                | US      |          |           |
| lach | Lausanne                   | CH      |          |           |
| lang | Lagos                      | NG      |          |           |
| lbpt | Lisbon                     | PT      |          |           |
| lclu | Luxembourg                 | LU      |          |           |
| ldao | Luanda                     | AO      |          |           |
| ljsk | Ljubljana                  | SI      |          |           |
| lmpe | Lima                       | PE      |          |           |
| lotg | Lome                       | TG      |          |           |
| louk | London                     | GB      |          |           |
| lsng | Lagos                      | NG      |          |           |
| luao | Luanda                     | AO      |          |           |
| lucd | Lubumbashi                 | CD      |          |           |
| luzm | Lusaka                     | ZM      |          |           |
| lzbo | La Paz                     | BO      |          |           |
| maph | Manila                     | PH      |          |           |
| mbau | Melbourne                  | AU      |          |           |
| mcom | Muscat                     | OM      |          |           |
| mcva | McLean                     | US      |          |           |
| mdes | Madrid                     | ES      |          |           |
| mifl | Miami                      | US      |          |           |
| mmbh | Manama                     | BH      |          |           |
| mnmn | Minneapolis                | US      |          |           |
| mnph | Manila                     | PH      |          |           |
| mnuk | Manchester                 | GB      |          |           |
| moca | Montreal                   | CA      |          |           |
| msfr | Marseille                  | FR      |          |           |
| muin | Mumbai                     | IN      |          |           |
| nrke | Nairobi                    | KE      |          |           |
| nyny | New York City              | US      |          |           |
| osjp | Osaka                      | JP      |          |           |
| osno | Oslo                       | NO      |          |           |
| oubf | Ouagadougou                | BF      |          |           |
| owca | Ottawa                     | CA      |          |           |
| pabt | Paro                       | BT      | 27.4305  | 89.4133   |
| paca | Palo Alto                  | US      |          |           |
| pafr | Paris                      | FR      |          |           |
| pbpa | Pittsburgh                 | US      |          |           |
| pcpa | Panama                     | PA      |          |           |
| peau | Perth                      | AU      |          |           |
| pgbr | Ponta Grossa               | BR      |          |           |
| plmu | Port Louis                 | MU      |          |           |
| pmsr | Paramaribo                 | SR      |          |           |
| poor | Portland                   | US      |          |           |
| ppkh | Phnom Penh                 | KH      |          |           |
| prau | Perth                      | AU      |          |           |
| prcz | Prague                     | CZ      |          |           |
| pxaz | Phoenix                    | US      |          |           |
| qtec | Quito                      | EC      |          |           |
| raps | Ramallah                   | PS      |          |           |
| rasa | Riyadh                     | SA      |          |           |
| renv | Reno                       | US      |          |           |
| rglv | Riga                       | LV      |          |           |
| rkis | Reykjavik                  | IS      |          |           |
| rmit | Rome                       | IT      |          |           |
| rmva | Richmond                   | US      |          |           |
| sbat | Salzburg                   | AT      |          |           |
| sbbl | Gustavia                   | BL      | 17.8962  | -62.8498  |
| sbid | Surabaya                   | ID      |          |           |
| scdo | Santiago de los Caballeros | DO      |          |           |
| sckz | Semey                      | KZ      |          |           |
| sekr | Seoul                      | KR      |          |           |
| sewa | Seattle                    | US      |          |           |
| sfca | San Francisco              | US      |          |           |
| sgde | Stuttgart                  | DE      |          |           |
| sgsg | Singapore                  | SG      |          |           |
| sgut | Saint George               | US      |          |           |
| shse | Stockholm                  | SE      |          |           |
| sjba | Sarajevo                   | BA      |          |           |
| sjca | San Jose                   | US      |          |           |
| sjcr | San Jose                   | CR      |          |           |
| sjpr | San Juan                   | PR      |          |           |
| skmk | Skopje                     | MK      |          |           |
| slut | Salt Lake City             | US      |          |           |
| sobg | Sofia                      | BG      |          |           |
| spbr | Sao Paulo                  | BR      |          |           |
| sphn | San Pedro Sula             | HN      |          |           |
| stca | Saskatoon                  | CA      |          |           |
| stcl | Santiago                   | CL      |          |           |
| syau | Sydney                     | AU      |          |           |
| taee | Tallinn                    | EE      |          |           |
| tafi | Tampere                    | FI      |          |           |
| tafl | Tampa                      | US      |          |           |
| tagu | Tamuning                   | GU      |          |           |
| tail | Tel Aviv                   | IL      |          |           |
| tatw | Taipei                     | TW      |          |           |
| tctv | Funafuti                   | TV      | -8.5243  | 179.1942  |
| tkjp | Tokyo                      | JP      |          |           |
| tlgr | Thessaloniki               | GR      |          |           |
| tojp | Tokyo                      | JP      |          |           |
| tptw | Taipei                     | TW      |          |           |
| trno | Trondheim                  | NO      |          |           |
| tuit | Turin                      | IT      |          |           |
| vcca | Vancouver                  | CA      |          |           |
| viat | Vienna                     | AT      |          |           |
| wapl | Warsaw                     | PL      |          |           |
| wpca | Winnipeg                   | CA      |          |           |
| wspl | Warsaw                     | PL      |          |           |
| yamm | Yangon                     | MM      |          |           |
| ykid | Yogyakarta                 | ID      |          |           |
| yvam | Yerevan                    | AM      |          |           |
| zghr | Zagreb                     | HR      |          |           |
| zhch | Zuerich                    | CH      |          |           |
| zrch | Zuerich                    | CH      |          |           |
| zuch | Zuerich                    | CH      |          |           |

## PCH (Packet Clearing House, AS42)

**Labels:** *.pch
**IPs:** 45.112.180.0/24, 45.112.182.0/24, 63.246.32.0/24, 63.246.34.0/23, 63.246.36.0/24, 63.246.38.0/23
**IPs:** 63.246.40.0/22, 63.246.44.0/24, 63.246.47.0/24, 64.78.200.0/21, 66.96.112.0/23, 66.96.114.0/24
**IPs:** 66.96.117.0/24, 66.96.118.0/23, 66.96.120.0/23, 66.96.123.0/24, 66.96.124.0/23, 66.96.126.0/24
**IPs:** 66.102.32.0/23, 66.102.34.0/24, 66.102.37.0/24, 66.102.38.0/23, 66.102.40.0/23, 66.102.43.0/24
**IPs:** 66.102.44.0/23, 66.185.112.0/22, 66.185.116.0/23, 66.185.118.0/24, 66.185.120.0/22, 66.185.124.0/23
**IPs:** 66.185.127.0/24, 67.21.37.0/24, 67.22.112.0/21, 68.65.112.0/21, 70.40.0.0/20, 72.0.48.0/20
**IPs:** 74.63.16.0/20, 74.80.67.0/24, 74.80.70.0/23, 74.80.73.0/24, 74.80.74.0/23, 74.80.77.0/24
**IPs:** 74.80.78.0/23, 74.80.80.0/24, 74.80.82.0/23, 74.80.84.0/23, 74.80.88.0/23, 74.80.91.0/24
**IPs:** 74.80.93.0/24, 74.80.94.0/23, 74.80.96.0/23, 74.80.98.0/24, 74.80.100.0/23, 74.80.103.0/24
**IPs:** 74.80.107.0/24, 74.80.108.0/22, 74.80.112.0/22, 74.80.116.0/23, 74.80.120.0/24, 74.80.123.0/24
**IPs:** 74.80.125.0/24, 74.80.127.0/24, 103.52.24.0/22, 114.69.222.0/24, 160.0.64.0/23, 160.0.66.0/24
**IPs:** 160.0.68.0/24, 160.0.70.0/23, 160.0.72.0/23, 160.0.97.0/24, 160.0.98.0/24, 160.0.104.0/23
**IPs:** 170.210.180.0/24, 189.201.244.0/23, 194.0.17.0/24, 194.0.27.0/24, 194.0.36.0/24, 194.0.42.0/24
**IPs:** 194.117.58.0/24, 198.182.167.0/24, 199.4.137.0/24, 199.184.182.0/23, 199.254.171.0/24, 200.108.148.0/24
**IPs:** 203.119.112.0/24, 204.14.112.0/21, 204.19.119.0/24, 204.26.57.0/24, 204.61.216.0/23, 205.132.46.0/23
**IPs:** 206.51.254.0/23, 206.108.113.0/24, 206.223.122.0/24, 207.34.6.0/23, 208.67.88.0/22, 2001:500:14::/48
**IPs:** 2001:500:7d::/48, 2001:500:83::/48, 2001:678:3::/48, 2001:678:28::/48, 2001:678:4c::/48, 2001:678:60::/48
**IPs:** 2001:678:94::/48, 2001:678:eac::/48, 2001:dd8:1f::/48, 2620:171:1::/48, 2620:171:2::/48, 2620:171:4::/48
**IPs:** 2620:171:8::/46, 2620:171:c::/47, 2620:171:f::/48, 2620:171:10::/48, 2620:171:13::/48, 2620:171:17::/48
**IPs:** 2620:171:18::/48, 2620:171:1a::/47, 2620:171:1c::/48, 2620:171:1f::/48, 2620:171:23::/48, 2620:171:25::/48
**IPs:** 2620:171:26::/48, 2620:171:28::/48, 2620:171:2a::/47, 2620:171:2c::/48, 2620:171:30::/45, 2620:171:38::/48
**IPs:** 2620:171:3b::/48, 2620:171:3c::/48, 2620:171:40::/45, 2620:171:48::/47, 2620:171:4c::/48, 2620:171:50::/48
**IPs:** 2620:171:53::/48, 2620:171:54::/46, 2620:171:58::/47, 2620:171:5a::/48, 2620:171:5d::/48, 2620:171:60::/48
**IPs:** 2620:171:62::/47, 2620:171:64::/46, 2620:171:68::/47, 2620:171:6c::/48, 2620:171:71::/48, 2620:171:72::/48
**IPs:** 2620:171:75::/48, 2620:171:7d::/48, 2620:171:8b::/48, 2620:171:93::/48, 2620:171:9d::/48, 2620:171:9f::/48
**IPs:** 2620:171:a4::/47, 2620:171:a7::/48, 2620:171:aa::/47, 2620:171:ac::/48, 2620:171:b4::/47, 2620:171:b6::/48
**IPs:** 2620:171:ba::/47, 2620:171:bc::/48, 2620:171:bf::/48, 2620:171:c0::/48, 2620:171:c3::/48, 2620:171:c4::/47
**IPs:** 2620:171:c8::/47, 2620:171:cb::/48, 2620:171:cc::/46, 2620:171:d1::/48, 2620:171:d3::/48, 2620:171:d4::/47
**IPs:** 2620:171:d6::/48, 2620:171:d9::/48, 2620:171:da::/48, 2620:171:dc::/46, 2620:171:e0::/43, 2620:171:125::/48
**IPs:** 2620:171:800::/45, 2620:171:808::/46, 2620:171:80c::/47, 2620:171:811::/48, 2620:171:812::/47, 2620:171:814::/47
**IPs:** 2620:171:a00::/44, 2620:171:c00::/45, 2620:171:f00::/45, 2800:110:10::/48, 2801:c4:c0::/44, 2801:140:10::/48

The prefixes announced by AS42 (WoodyNet), the anycast network of PCH (many ccTLDs, among others). Labels are `N.<code>.pch` (`8.fra.pch`), where the code is an IATA-style code.

**Source:** PCH anycast page (https://www.pch.net/services/anycast).
Unknowns: `ach`, `qls`, `pss` and `ndd`.
Other missing codes are resolved naturally.

| code | city        | country |
|------|-------------|---------|
| jhb  | Johor Bahru | MY      |
| jib  | Djibouti    | DJ      |
| kef  | Reykjavik   | IS      |
| kla  | Kampala     | UG      |
| pbm  | Paramaribo  | SR      |
| pcb  | Jakarta     | ID      |
| qpg  | Singapore   | SG      |
| sxf  | Berlin      | DE      |
| tmp  | Tampere     | FI      |

## E-root (NASA)

**IPs:** 192.203.230.10, 2001:500:a8::e
**Labels:** *.eroot

The addresses of `e.root-servers.net`, announced through both PCH (AS42) and Cloudflare (AS13335). Labels are `<n><nn>.<code>.eroot`:
`c` nodes use uppercase IATA codes (Cloudflare), `p` nodes use PCH's codes and `n` nodes are NASA's own (`nuq`).

**Source:** root-servers.org list of E-root sites (https://root-servers.org).
Other missing codes are resolved naturally.

| code | city          | country |
|------|---------------|---------|
| ach  | Zuerich       | CH      |
| atlc | Atlanta       | US      |
| doh  | Doha          | QA      |
| dvn  | Davenport     | US      |
| jhb  | Johor Bahru   | MY      |
| jib  | Djibouti      | DJ      |
| kef  | Reykjavik     | IS      |
| lpb  | La Paz        | BO      |
| nou  | Noumea        | NC      |
| nuq  | Mountain View | US      |
| pbm  | Paramaribo    | SR      |
| pcb  | Jakarta       | ID      |
| qls  | Lausanne      | CH      |
| qpg  | Singapore     | SG      |
| sxf  | Berlin        | DE      |
| tmp  | Tampere       | FI      |
| yia  | Yogyakarta    | ID      |

## F-root (ISC)

**IPs:** 192.5.5.241, 2001:500:2f::f
**Labels:** *.f.root-servers.org

The addresses of `f.root-servers.net`, announced by AS3557 and mostly through Cloudflare (AS13335).
Labels are `<CODE>.cf.f.root-servers.org` (uppercase IATA codes, Cloudflare's sites) and `<code><n>f.f.root-servers.org` (ISC's own nodes, `fra1f`).

**Source:** root-servers.org

| code  | city       | country |
|-------|------------|---------|
| doh   | Doha       | QA      |
| kef   | Reykjavik  | IS      |
| kun1f | Kaunas     | LT      |
| lpb   | La Paz     | BO      |
| lpb1f | La Paz     | BO      |
| nou   | Noumea     | NC      |
| pbm   | Paramaribo | SR      |
| zdm   | Ramallah   | PS      |

## G-root (US DoD)

**IPs:** 192.112.36.4, 2001:500:12::d0d
**Labels:** groot-*

The addresses of `g.root-servers.net`, announced by AS5927 (US Department of Defense).
Labels are `groot-<site>-<n>` (`groot-eur1-2`).

**Source:** root-servers.org list of G-root sites (https://root-servers.org)

| code | city        | country |
|------|-------------|---------|
| con1 | Columbus    | US      |
| con2 | San Antonio | US      |
| eur1 | Stuttgart   | DE      |
| pac1 | Honolulu    | US      |
| pac2 | Tokyo       | JP      |

## H-root (US Army Research Laboratory)

**IPs:** 198.97.190.53, 2001:500:1::53
**Labels:** *.h.root-servers.org

The addresses of `h.root-servers.net`, announced by AS1508 (US Army, DoD) through NetActuate (AS36236).
Labels are `001.<code>.h.root-servers.org`.

**Source:** root-servers.org list of H-root sites (https://root-servers.org)

| code | city                    | country | lat     | lon      |
|------|-------------------------|---------|---------|----------|
| apg  | Aberdeen Proving Ground | US      | 39.4762 | -76.1192 |
| nzy  | San Diego               | US      |         |          |

## I-root (Netnod)

**IPs:** 192.36.148.17, 2001:7fe::53

The addresses of `i.root-servers.net`, announced by AS29216 (Netnod).
Labels are `s1.<code>` with a three-letter site code.

**Source:** root-servers.org list of I-root sites (https://root-servers.org)
Unknown: `amz`, `thr`, `mco`, `lul`, `org` and `rwx`.

| code | city             | country | lat     | lon      |
|------|------------------|---------|---------|----------|
| amx  | Amsterdam        | NL      |         |          |
| ank  | Ankara           | TR      |         |          |
| bnx  | Brussels         | BE      |         |          |
| ccp  | Santiago         | CL      |         |          |
| cmx  | Malmoe           | SE      |         |          |
| dbi  | Dubai            | AE      |         |          |
| fmt  | Fremont          | US      |         |          |
| gai  | Gais             | CH      | 47.3633 | 9.4538   |
| hkx  | Hong Kong        | HK      |         |          |
| jak  | Jakarta          | ID      |         |          |
| jbt  | Johannesburg     | ZA      |         |          |
| jpp  | Tokyo            | JP      |         |          |
| lnx  | London           | GB      |         |          |
| mln  | Milan            | IT      |         |          |
| mnp  | Minneapolis      | US      |         |          |
| mtv  | Montevideo       | UY      |         |          |
| nix  | Oslo             | NO      |         |          |
| pix  | Palo Alto        | US      |         |          |
| prt  | Perth            | AU      |         |          |
| rig  | Riga             | LV      |         |          |
| rox  | Bucharest        | RO      |         |          |
| sox  | Belgrade         | RS      |         |          |
| spb  | Saint Petersburg | RU      |         |          |
| stm  | Stockholm        | SE      |         |          |
| tai  | Taipei           | TW      |         |          |
| thi  | Thimphu          | BT      |         |          |
| trt  | Princes Town     | TT      | 10.2568 | -61.3682 |
| ukx  | Kyiv             | UA      |         |          |
| ula  | Ulan Bator       | MN      |         |          |
| vux  | Port Vila        | VU      |         |          |
| wel  | Wellington       | NZ      |         |          |
| wie  | Vienna           | AT      |         |          |
| yia  | Yogyakarta       | ID      |         |          |

## J-root (Verisign)

**IPs:** 192.58.128.30, 2001:503:c27::2:30

The addresses of `j.root-servers.net`, announced by several Verisign ASes.
Labels are `rootns-<site>` (`hostname.bind`) and `k.r.<site>.<locode>-0` (NSID).

**Source:** root-servers.org list of J-root sites (https://root-servers.org) and the LOCODE of each site in the NSID label (`k.r.elgva1.chgva-0`).
Unknown: `elmel` and `elpvg`.

| code     | city                      | country |
|----------|---------------------------|---------|
| elaep    | Buenos Aires              | AR      |
| elath    | Athens                    | GR      |
| elatl    | Atlanta                   | US      |
| elbcn    | Barcelona                 | ES      |
| elbeg    | Belgrade                  | RS      |
| elbne    | Brisbane                  | AU      |
| elbom    | Mumbai                    | IN      |
| elbts    | Bratislava                | SK      |
| elcgk    | Jakarta                   | ID      |
| elcor    | Cordoba                   | AR      |
| elcpt    | Cape Town                 | ZA      |
| eldac    | Dhaka                     | BD      |
| eldar    | Dar es Salaam             | TZ      |
| elden    | Denver                    | US      |
| eldmk    | Bangkok                   | TH      |
| eldsm    | Des Moines                | US      |
| eldub    | Dublin                    | IE      |
| eleau    | Eau Claire                | US      |
| eledi    | Edinburgh                 | GB      |
| elgmp    | Seoul                     | KR      |
| elgru    | Sao Paulo                 | BR      |
| elgva    | Geneve                    | CH      |
| elhel    | Helsinki                  | FI      |
| elhgh    | Hangzhou                  | CN      |
| elhkg    | Hong Kong                 | HK      |
| eliev    | Kyiv                      | UA      |
| eljib    | Djibouti                  | DJ      |
| eljnb    | Johannesburg              | ZA      |
| elklu    | Klagenfurt am Woerthersee | AT      |
| elkwi    | Kuwait City               | KW      |
| ellba    | Leeds                     | GB      |
| elled    | Saint Petersburg          | RU      |
| ellis    | Lisbon                    | PT      |
| ellju    | Ljubljana                 | SI      |
| ellos    | Lagos                     | NG      |
| ellux    | Luxembourg                | LU      |
| elmci    | Kansas City               | US      |
| elmct    | Muscat                    | OM      |
| elmdw    | Chicago                   | US      |
| elmle    | Male                      | MV      |
| elmnl    | Manila                    | PH      |
| elord    | Chicago                   | US      |
| elosl    | Oslo                      | NO      |
| eloul    | Oulu                      | FI      |
| elpar    | Paris                     | FR      |
| elpek    | Beijing                   | CN      |
| elper    | Perth                     | AU      |
| elphl    | Philadelphia              | US      |
| elpos    | Port of Spain             | TT      |
| elprg    | Prague                    | CZ      |
| elrix    | Riga                      | LV      |
| elrkv    | Reykjavik                 | IS      |
| elruh    | Riyadh                    | SA      |
| elscl    | Santiago                  | CL      |
| elsel    | Seoul                     | KR      |
| elsfo    | San Francisco             | US      |
| elsgu    | Saint George              | US      |
| elsin    | Singapore                 | SG      |
| elsjo    | San Jose                  | CR      |
| elsof    | Sofia                     | BG      |
| elsvo    | Moscow                    | RU      |
| elsyd    | Sydney                    | AU      |
| eltko    | Tokyo                     | JP      |
| eltll    | Tallinn                   | EE      |
| eltpa    | Tampa                     | US      |
| eltpe    | Taipei                    | TW      |
| eltrn    | Turin                     | IT      |
| eltxl    | Berlin                    | DE      |
| elvie    | Vienna                    | AT      |
| elvno    | Vilnius                   | LT      |
| elwil    | Nairobi                   | KE      |
| elywg    | Winnipeg                  | CA      |
| elyyc    | Calgary                   | CA      |
| elzag    | Zagreb                    | HR      |
| elzrh    | Zuerich                   | CH      |

## L-root (ICANN)

**IPs:** 199.7.83.42, 2001:500:9f::42

The addresses of `l.root-servers.net`, announced by AS20144 (ICANN).
Labels are `<cc>-<code>-<node>` (`de-ham-aa`).

**Source:** root-servers.org list of L-root sites (https://root-servers.org)
Unknown: `br-phb`, `br-fms`, `br-bcl`, `pt-cdo`, `cn-cna` and `ru-noi`.

| code    | city                 | country | lat     | lon      |
|---------|----------------------|---------|---------|----------|
| areza   | Buenos Aires         | AR      |         |          |
| aualx   | Sydney               | AU      |         |          |
| aukah   | Melbourne            | AU      |         |          |
| aumas   | Sydney               | AU      |         |          |
| azbak   | Baku                 | AZ      |         |          |
| bggoz   | Sofia                | BG      |         |          |
| brbhz   | Belo Horizonte       | BR      |         |          |
| brcfc   | Cacador              | BR      |         |          |
| brcrn   | Curitiba             | BR      |         |          |
| bygme   | Minsk                | BY      |         |          |
| cator   | Toronto              | CA      |         |          |
| cawnp   | Winnipeg             | CA      |         |          |
| cnbjd   | Beijing              | CN      |         |          |
| cnknm   | Kunming              | CN      |         |          |
| cnnhn   | Wuhan                | CN      |         |          |
| czxuy   | Prague               | CZ      |         |          |
| esepb   | El Prat de Llobregat | ES      |         |          |
| fitmp   | Tampere              | FI      |         |          |
| fmksa   | Kolonia              | FM      | 6.9643  | 158.2091 |
| grhkl   | Heraklion            | GR      | 35.3391 | 25.1333  |
| guhgt   | Hagatna              | GU      | 13.4748 | 144.7516 |
| itltn   | Latina               | IT      |         |          |
| kwcbg   | Kuwait City          | KW      |         |          |
| lkrml   | Colombo              | LK      |         |          |
| lytip   | Tripoli              | LY      |         |          |
| ncnou   | Noumea               | NC      |         |          |
| nzmae   | Mangere              | NZ      |         |          |
| ommsh   | Muscat               | OM      |         |          |
| pwror   | Koror                | PW      | 7.3433  | 134.4767 |
| rooti   | Otopeni              | RO      | 44.5508 | 26.0729  |
| twntc   | New Taipei           | TW      | 25.0120 | 121.4657 |
| uscgh   | Chicago              | US      |         |          |
| ushlm   | Chicago              | US      |         |          |
| uslgw   | Chicago              | US      |         |          |
| uslwc   | Lawrence             | US      |         |          |
| usrtv   | Reston               | US      |         |          |

## M-root (WIDE Project)

**IPs:** 202.12.27.33, 2001:dc3::35

Labels are `M-<IATA>-<node>`.

**Source:** root-servers.org list of M-root sites (https://root-servers.org)

| code    | city                 | country | lat     | lon      |
|---------|----------------------|---------|---------|----------|
| ubn     | Ulan Bator           | MN      |         |          |

## Fastly

**IPs:** 23.235.32.0/20, 43.249.72.0/22, 90.98.0.0/17, 90.98.128.0/18, 103.244.50.0/24, 103.245.222.0/23
**IPs:** 103.245.224.0/24, 104.156.80.0/20, 140.248.64.0/18, 140.248.128.0/17, 146.75.0.0/17, 151.101.0.0/16
**IPs:** 157.52.64.0/18, 167.82.0.0/17, 167.82.128.0/20, 167.82.160.0/20, 167.82.224.0/20, 172.111.64.0/18
**IPs:** 185.31.16.0/22, 199.27.72.0/21, 199.232.0.0/16, 2a04:4e40::/32, 2a04:4e42::/31, 2a04:4e44::/32

The published IP ranges of Fastly's CDN.
Labels are `cache-<code>-<icao><n>` (`cache-hhr-khhr2060036`): ICAO codes for the airport.

**Source:** https://api.fastly.com/public-ip-list, 2026-12-15.

| code | city              | country | lat     | lon       |
|------|-------------------|---------|---------|-----------|
| hhr  | Hawthorne         | US      | 33.9164 | -118.3526 |
| toj  | Torrejon de Ardoz | ES      |         |           |
| wsi  | Sydney            | AU      |         |           |

## Google Public DNS

**Labels:** gpdns-*

The labels (`gpdns-fra`) in CHAOS replies from Google Public DNS.

| code | city     | country |
|------|----------|---------|
| dia  | Doha     | QA      |
| hem  | Hamina   | FI      |
| mil  | Milan    | IT      |
| tsa  | Taipei   | TW      |

## NTT (AS2914)

**IPs:** 129.250.35.251, 2001:418:3ff::1:53
**Labels:** *.gin.ntt.net

NTT's resolvers (`dnsres02.amstnl07.nl.to.gin.ntt.net`).

**Source:** NSIDs of the resolvers at 129.250.35.251 and 2001:418:3ff::1:53, LACeS pipeline, 2026-12-17.

| code   | city              | country |
|--------|-------------------|---------|
| amstnl | Amsterdam         | NL      |
| asbnva | Ashburn           | US      |
| atlnga | Atlanta           | US      |
| chcgil | Chicago           | US      |
| dllstx | Dallas            | US      |
| frnkge | Frankfurt am Main | DE      |
| londen | London            | GB      |
| lsanca | Los Angeles       | US      |
| mdrdsp | Madrid            | ES      |
| miamfl | Miami             | US      |
| mlanit | Milan             | IT      |
| nwrknj | Newark            | US      |
| nycmny | New York City     | US      |
| osakjp | Osaka             | JP      |
| parsfr | Paris             | FR      |
| plalca | Palo Alto         | US      |
| saplbr | Sao Paulo         | BR      |
| seolko | Seoul             | KR      |
| sngpsi | Singapore         | SG      |
| snjsca | San Jose          | US      |
| sttlwa | Seattle           | US      |
| taiptw | Taipei            | TW      |
| tkokhk | Hong Kong         | HK      |
| tokyjp | Tokyo             | JP      |
| vienat | Vienna            | AT      |
