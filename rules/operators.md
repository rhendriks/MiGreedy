# Operator code rules

Specific rules for operators that generic rules misinterpreted.
Ambiguity is unavoidable, this file ensures correct mappings when the rules misclassify locations.

## Format

One `##` section per operator. Under it:

- an `IPs:` line listing the IP addresses/prefixes of the operator's service
- an optional `Source:` line,
- a table with columns `code`, `city`, `country`.

## CZ.NIC

**IPs:** 194.0.12.1, 194.0.13.1, 194.0.14.1, 193.29.206.1, 2001:678:f::1, 2001:678:10::1, 2001:678:11::1, 2001:678:1::1

The addresses of `a`, `b`, `c` and `d.ns.nic.cz`.

**Source:** NSIDs (`dns-<code>-NN.nic.cz`) checked against stats.nic.cz/dashboard/en/Traffic.html, 2026-10-19

| code      | city      | country |
|-----------|-----------|---------|
| cra       | Prague    | CZ      |
| chile     | Santiago  | CL      |
| cosmonova | Kyiv      | UA      |
| nsw       | Sydney    | AU      |
| sixusa    | Seattle   | US      |

## RcodeZero DNS (r.ns.at)

**IPs:** 194.0.25.10, 2001:678:20::10

The addresses of `r.ns.at`.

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
