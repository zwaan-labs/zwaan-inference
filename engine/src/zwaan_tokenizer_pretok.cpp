// Zwaan Native Tokenizer Family Pre-Tokenizers (Z8.3).
// Manual C++17 Unicode scanners matching llama.cpp (1579b02) src/unicode.cpp & src/llama-vocab.cpp.
// Zero std::regex overhead, zero external runtime dependencies.

#include "zwaan_tokenizer.h"
#include "zwaan_unicode_tables.h"

#include <utility>

namespace zwaan::native::detail {

namespace {

// Unicode General Categories M* (marks), P* (punctuation), S* (symbols) — Python unicodedata 16.0.0.
static constexpr unicode::CpRange kMarkRanges[] = {
    {0x300u,0x36Fu}, {0x483u,0x489u}, {0x591u,0x5BDu}, {0x5BFu,0x5BFu}, {0x5C1u,0x5C2u}, {0x5C4u,0x5C5u}, {0x5C7u,0x5C7u},
    {0x610u,0x61Au}, {0x64Bu,0x65Fu}, {0x670u,0x670u}, {0x6D6u,0x6DCu}, {0x6DFu,0x6E4u}, {0x6E7u,0x6E8u}, {0x6EAu,0x6EDu},
    {0x711u,0x711u}, {0x730u,0x74Au}, {0x7A6u,0x7B0u}, {0x7EBu,0x7F3u}, {0x7FDu,0x7FDu}, {0x816u,0x819u}, {0x81Bu,0x823u},
    {0x825u,0x827u}, {0x829u,0x82Du}, {0x859u,0x85Bu}, {0x897u,0x89Fu}, {0x8CAu,0x8E1u}, {0x8E3u,0x903u}, {0x93Au,0x93Cu},
    {0x93Eu,0x94Fu}, {0x951u,0x957u}, {0x962u,0x963u}, {0x981u,0x983u}, {0x9BCu,0x9BCu}, {0x9BEu,0x9C4u}, {0x9C7u,0x9C8u},
    {0x9CBu,0x9CDu}, {0x9D7u,0x9D7u}, {0x9E2u,0x9E3u}, {0x9FEu,0x9FEu}, {0xA01u,0xA03u}, {0xA3Cu,0xA3Cu}, {0xA3Eu,0xA42u},
    {0xA47u,0xA48u}, {0xA4Bu,0xA4Du}, {0xA51u,0xA51u}, {0xA70u,0xA71u}, {0xA75u,0xA75u}, {0xA81u,0xA83u}, {0xABCu,0xABCu},
    {0xABEu,0xAC5u}, {0xAC7u,0xAC9u}, {0xACBu,0xACDu}, {0xAE2u,0xAE3u}, {0xAFAu,0xAFFu}, {0xB01u,0xB03u}, {0xB3Cu,0xB3Cu},
    {0xB3Eu,0xB44u}, {0xB47u,0xB48u}, {0xB4Bu,0xB4Du}, {0xB55u,0xB57u}, {0xB62u,0xB63u}, {0xB82u,0xB82u}, {0xBBEu,0xBC2u},
    {0xBC6u,0xBC8u}, {0xBCAu,0xBCDu}, {0xBD7u,0xBD7u}, {0xC00u,0xC04u}, {0xC3Cu,0xC3Cu}, {0xC3Eu,0xC44u}, {0xC46u,0xC48u},
    {0xC4Au,0xC4Du}, {0xC55u,0xC56u}, {0xC62u,0xC63u}, {0xC81u,0xC83u}, {0xCBCu,0xCBCu}, {0xCBEu,0xCC4u}, {0xCC6u,0xCC8u},
    {0xCCAu,0xCCDu}, {0xCD5u,0xCD6u}, {0xCE2u,0xCE3u}, {0xCF3u,0xCF3u}, {0xD00u,0xD03u}, {0xD3Bu,0xD3Cu}, {0xD3Eu,0xD44u},
    {0xD46u,0xD48u}, {0xD4Au,0xD4Du}, {0xD57u,0xD57u}, {0xD62u,0xD63u}, {0xD81u,0xD83u}, {0xDCAu,0xDCAu}, {0xDCFu,0xDD4u},
    {0xDD6u,0xDD6u}, {0xDD8u,0xDDFu}, {0xDF2u,0xDF3u}, {0xE31u,0xE31u}, {0xE34u,0xE3Au}, {0xE47u,0xE4Eu}, {0xEB1u,0xEB1u},
    {0xEB4u,0xEBCu}, {0xEC8u,0xECEu}, {0xF18u,0xF19u}, {0xF35u,0xF35u}, {0xF37u,0xF37u}, {0xF39u,0xF39u}, {0xF3Eu,0xF3Fu},
    {0xF71u,0xF84u}, {0xF86u,0xF87u}, {0xF8Du,0xF97u}, {0xF99u,0xFBCu}, {0xFC6u,0xFC6u}, {0x102Bu,0x103Eu}, {0x1056u,0x1059u},
    {0x105Eu,0x1060u}, {0x1062u,0x1064u}, {0x1067u,0x106Du}, {0x1071u,0x1074u}, {0x1082u,0x108Du}, {0x108Fu,0x108Fu}, {0x109Au,0x109Du},
    {0x135Du,0x135Fu}, {0x1712u,0x1715u}, {0x1732u,0x1734u}, {0x1752u,0x1753u}, {0x1772u,0x1773u}, {0x17B4u,0x17D3u}, {0x17DDu,0x17DDu},
    {0x180Bu,0x180Du}, {0x180Fu,0x180Fu}, {0x1885u,0x1886u}, {0x18A9u,0x18A9u}, {0x1920u,0x192Bu}, {0x1930u,0x193Bu}, {0x1A17u,0x1A1Bu},
    {0x1A55u,0x1A5Eu}, {0x1A60u,0x1A7Cu}, {0x1A7Fu,0x1A7Fu}, {0x1AB0u,0x1ACEu}, {0x1B00u,0x1B04u}, {0x1B34u,0x1B44u}, {0x1B6Bu,0x1B73u},
    {0x1B80u,0x1B82u}, {0x1BA1u,0x1BADu}, {0x1BE6u,0x1BF3u}, {0x1C24u,0x1C37u}, {0x1CD0u,0x1CD2u}, {0x1CD4u,0x1CE8u}, {0x1CEDu,0x1CEDu},
    {0x1CF4u,0x1CF4u}, {0x1CF7u,0x1CF9u}, {0x1DC0u,0x1DFFu}, {0x20D0u,0x20F0u}, {0x2CEFu,0x2CF1u}, {0x2D7Fu,0x2D7Fu}, {0x2DE0u,0x2DFFu},
    {0x302Au,0x302Fu}, {0x3099u,0x309Au}, {0xA66Fu,0xA672u}, {0xA674u,0xA67Du}, {0xA69Eu,0xA69Fu}, {0xA6F0u,0xA6F1u}, {0xA802u,0xA802u},
    {0xA806u,0xA806u}, {0xA80Bu,0xA80Bu}, {0xA823u,0xA827u}, {0xA82Cu,0xA82Cu}, {0xA880u,0xA881u}, {0xA8B4u,0xA8C5u}, {0xA8E0u,0xA8F1u},
    {0xA8FFu,0xA8FFu}, {0xA926u,0xA92Du}, {0xA947u,0xA953u}, {0xA980u,0xA983u}, {0xA9B3u,0xA9C0u}, {0xA9E5u,0xA9E5u}, {0xAA29u,0xAA36u},
    {0xAA43u,0xAA43u}, {0xAA4Cu,0xAA4Du}, {0xAA7Bu,0xAA7Du}, {0xAAB0u,0xAAB0u}, {0xAAB2u,0xAAB4u}, {0xAAB7u,0xAAB8u}, {0xAABEu,0xAABFu},
    {0xAAC1u,0xAAC1u}, {0xAAEBu,0xAAEFu}, {0xAAF5u,0xAAF6u}, {0xABE3u,0xABEAu}, {0xABECu,0xABEDu}, {0xFB1Eu,0xFB1Eu}, {0xFE00u,0xFE0Fu},
    {0xFE20u,0xFE2Fu}, {0x101FDu,0x101FDu}, {0x102E0u,0x102E0u}, {0x10376u,0x1037Au}, {0x10A01u,0x10A03u}, {0x10A05u,0x10A06u}, {0x10A0Cu,0x10A0Fu},
    {0x10A38u,0x10A3Au}, {0x10A3Fu,0x10A3Fu}, {0x10AE5u,0x10AE6u}, {0x10D24u,0x10D27u}, {0x10D69u,0x10D6Du}, {0x10EABu,0x10EACu}, {0x10EFCu,0x10EFFu},
    {0x10F46u,0x10F50u}, {0x10F82u,0x10F85u}, {0x11000u,0x11002u}, {0x11038u,0x11046u}, {0x11070u,0x11070u}, {0x11073u,0x11074u}, {0x1107Fu,0x11082u},
    {0x110B0u,0x110BAu}, {0x110C2u,0x110C2u}, {0x11100u,0x11102u}, {0x11127u,0x11134u}, {0x11145u,0x11146u}, {0x11173u,0x11173u}, {0x11180u,0x11182u},
    {0x111B3u,0x111C0u}, {0x111C9u,0x111CCu}, {0x111CEu,0x111CFu}, {0x1122Cu,0x11237u}, {0x1123Eu,0x1123Eu}, {0x11241u,0x11241u}, {0x112DFu,0x112EAu},
    {0x11300u,0x11303u}, {0x1133Bu,0x1133Cu}, {0x1133Eu,0x11344u}, {0x11347u,0x11348u}, {0x1134Bu,0x1134Du}, {0x11357u,0x11357u}, {0x11362u,0x11363u},
    {0x11366u,0x1136Cu}, {0x11370u,0x11374u}, {0x113B8u,0x113C0u}, {0x113C2u,0x113C2u}, {0x113C5u,0x113C5u}, {0x113C7u,0x113CAu}, {0x113CCu,0x113D0u},
    {0x113D2u,0x113D2u}, {0x113E1u,0x113E2u}, {0x11435u,0x11446u}, {0x1145Eu,0x1145Eu}, {0x114B0u,0x114C3u}, {0x115AFu,0x115B5u}, {0x115B8u,0x115C0u},
    {0x115DCu,0x115DDu}, {0x11630u,0x11640u}, {0x116ABu,0x116B7u}, {0x1171Du,0x1172Bu}, {0x1182Cu,0x1183Au}, {0x11930u,0x11935u}, {0x11937u,0x11938u},
    {0x1193Bu,0x1193Eu}, {0x11940u,0x11940u}, {0x11942u,0x11943u}, {0x119D1u,0x119D7u}, {0x119DAu,0x119E0u}, {0x119E4u,0x119E4u}, {0x11A01u,0x11A0Au},
    {0x11A33u,0x11A39u}, {0x11A3Bu,0x11A3Eu}, {0x11A47u,0x11A47u}, {0x11A51u,0x11A5Bu}, {0x11A8Au,0x11A99u}, {0x11C2Fu,0x11C36u}, {0x11C38u,0x11C3Fu},
    {0x11C92u,0x11CA7u}, {0x11CA9u,0x11CB6u}, {0x11D31u,0x11D36u}, {0x11D3Au,0x11D3Au}, {0x11D3Cu,0x11D3Du}, {0x11D3Fu,0x11D45u}, {0x11D47u,0x11D47u},
    {0x11D8Au,0x11D8Eu}, {0x11D90u,0x11D91u}, {0x11D93u,0x11D97u}, {0x11EF3u,0x11EF6u}, {0x11F00u,0x11F01u}, {0x11F03u,0x11F03u}, {0x11F34u,0x11F3Au},
    {0x11F3Eu,0x11F42u}, {0x11F5Au,0x11F5Au}, {0x13440u,0x13440u}, {0x13447u,0x13455u}, {0x1611Eu,0x1612Fu}, {0x16AF0u,0x16AF4u}, {0x16B30u,0x16B36u},
    {0x16F4Fu,0x16F4Fu}, {0x16F51u,0x16F87u}, {0x16F8Fu,0x16F92u}, {0x16FE4u,0x16FE4u}, {0x16FF0u,0x16FF1u}, {0x1BC9Du,0x1BC9Eu}, {0x1CF00u,0x1CF2Du},
    {0x1CF30u,0x1CF46u}, {0x1D165u,0x1D169u}, {0x1D16Du,0x1D172u}, {0x1D17Bu,0x1D182u}, {0x1D185u,0x1D18Bu}, {0x1D1AAu,0x1D1ADu}, {0x1D242u,0x1D244u},
    {0x1DA00u,0x1DA36u}, {0x1DA3Bu,0x1DA6Cu}, {0x1DA75u,0x1DA75u}, {0x1DA84u,0x1DA84u}, {0x1DA9Bu,0x1DA9Fu}, {0x1DAA1u,0x1DAAFu}, {0x1E000u,0x1E006u},
    {0x1E008u,0x1E018u}, {0x1E01Bu,0x1E021u}, {0x1E023u,0x1E024u}, {0x1E026u,0x1E02Au}, {0x1E08Fu,0x1E08Fu}, {0x1E130u,0x1E136u}, {0x1E2AEu,0x1E2AEu},
    {0x1E2ECu,0x1E2EFu}, {0x1E4ECu,0x1E4EFu}, {0x1E5EEu,0x1E5EFu}, {0x1E8D0u,0x1E8D6u}, {0x1E944u,0x1E94Au}, {0xE0100u,0xE01EFu},
};

static constexpr unicode::CpRange kPunctRanges[] = {
    {0x21u,0x23u}, {0x25u,0x2Au}, {0x2Cu,0x2Fu}, {0x3Au,0x3Bu}, {0x3Fu,0x40u}, {0x5Bu,0x5Du}, {0x5Fu,0x5Fu},
    {0x7Bu,0x7Bu}, {0x7Du,0x7Du}, {0xA1u,0xA1u}, {0xA7u,0xA7u}, {0xABu,0xABu}, {0xB6u,0xB7u}, {0xBBu,0xBBu},
    {0xBFu,0xBFu}, {0x37Eu,0x37Eu}, {0x387u,0x387u}, {0x55Au,0x55Fu}, {0x589u,0x58Au}, {0x5BEu,0x5BEu}, {0x5C0u,0x5C0u},
    {0x5C3u,0x5C3u}, {0x5C6u,0x5C6u}, {0x5F3u,0x5F4u}, {0x609u,0x60Au}, {0x60Cu,0x60Du}, {0x61Bu,0x61Bu}, {0x61Du,0x61Fu},
    {0x66Au,0x66Du}, {0x6D4u,0x6D4u}, {0x700u,0x70Du}, {0x7F7u,0x7F9u}, {0x830u,0x83Eu}, {0x85Eu,0x85Eu}, {0x964u,0x965u},
    {0x970u,0x970u}, {0x9FDu,0x9FDu}, {0xA76u,0xA76u}, {0xAF0u,0xAF0u}, {0xC77u,0xC77u}, {0xC84u,0xC84u}, {0xDF4u,0xDF4u},
    {0xE4Fu,0xE4Fu}, {0xE5Au,0xE5Bu}, {0xF04u,0xF12u}, {0xF14u,0xF14u}, {0xF3Au,0xF3Du}, {0xF85u,0xF85u}, {0xFD0u,0xFD4u},
    {0xFD9u,0xFDAu}, {0x104Au,0x104Fu}, {0x10FBu,0x10FBu}, {0x1360u,0x1368u}, {0x1400u,0x1400u}, {0x166Eu,0x166Eu}, {0x169Bu,0x169Cu},
    {0x16EBu,0x16EDu}, {0x1735u,0x1736u}, {0x17D4u,0x17D6u}, {0x17D8u,0x17DAu}, {0x1800u,0x180Au}, {0x1944u,0x1945u}, {0x1A1Eu,0x1A1Fu},
    {0x1AA0u,0x1AA6u}, {0x1AA8u,0x1AADu}, {0x1B4Eu,0x1B4Fu}, {0x1B5Au,0x1B60u}, {0x1B7Du,0x1B7Fu}, {0x1BFCu,0x1BFFu}, {0x1C3Bu,0x1C3Fu},
    {0x1C7Eu,0x1C7Fu}, {0x1CC0u,0x1CC7u}, {0x1CD3u,0x1CD3u}, {0x2010u,0x2027u}, {0x2030u,0x2043u}, {0x2045u,0x2051u}, {0x2053u,0x205Eu},
    {0x207Du,0x207Eu}, {0x208Du,0x208Eu}, {0x2308u,0x230Bu}, {0x2329u,0x232Au}, {0x2768u,0x2775u}, {0x27C5u,0x27C6u}, {0x27E6u,0x27EFu},
    {0x2983u,0x2998u}, {0x29D8u,0x29DBu}, {0x29FCu,0x29FDu}, {0x2CF9u,0x2CFCu}, {0x2CFEu,0x2CFFu}, {0x2D70u,0x2D70u}, {0x2E00u,0x2E2Eu},
    {0x2E30u,0x2E4Fu}, {0x2E52u,0x2E5Du}, {0x3001u,0x3003u}, {0x3008u,0x3011u}, {0x3014u,0x301Fu}, {0x3030u,0x3030u}, {0x303Du,0x303Du},
    {0x30A0u,0x30A0u}, {0x30FBu,0x30FBu}, {0xA4FEu,0xA4FFu}, {0xA60Du,0xA60Fu}, {0xA673u,0xA673u}, {0xA67Eu,0xA67Eu}, {0xA6F2u,0xA6F7u},
    {0xA874u,0xA877u}, {0xA8CEu,0xA8CFu}, {0xA8F8u,0xA8FAu}, {0xA8FCu,0xA8FCu}, {0xA92Eu,0xA92Fu}, {0xA95Fu,0xA95Fu}, {0xA9C1u,0xA9CDu},
    {0xA9DEu,0xA9DFu}, {0xAA5Cu,0xAA5Fu}, {0xAADEu,0xAADFu}, {0xAAF0u,0xAAF1u}, {0xABEBu,0xABEBu}, {0xFD3Eu,0xFD3Fu}, {0xFE10u,0xFE19u},
    {0xFE30u,0xFE52u}, {0xFE54u,0xFE61u}, {0xFE63u,0xFE63u}, {0xFE68u,0xFE68u}, {0xFE6Au,0xFE6Bu}, {0xFF01u,0xFF03u}, {0xFF05u,0xFF0Au},
    {0xFF0Cu,0xFF0Fu}, {0xFF1Au,0xFF1Bu}, {0xFF1Fu,0xFF20u}, {0xFF3Bu,0xFF3Du}, {0xFF3Fu,0xFF3Fu}, {0xFF5Bu,0xFF5Bu}, {0xFF5Du,0xFF5Du},
    {0xFF5Fu,0xFF65u}, {0x10100u,0x10102u}, {0x1039Fu,0x1039Fu}, {0x103D0u,0x103D0u}, {0x1056Fu,0x1056Fu}, {0x10857u,0x10857u}, {0x1091Fu,0x1091Fu},
    {0x1093Fu,0x1093Fu}, {0x10A50u,0x10A58u}, {0x10A7Fu,0x10A7Fu}, {0x10AF0u,0x10AF6u}, {0x10B39u,0x10B3Fu}, {0x10B99u,0x10B9Cu}, {0x10D6Eu,0x10D6Eu},
    {0x10EADu,0x10EADu}, {0x10F55u,0x10F59u}, {0x10F86u,0x10F89u}, {0x11047u,0x1104Du}, {0x110BBu,0x110BCu}, {0x110BEu,0x110C1u}, {0x11140u,0x11143u},
    {0x11174u,0x11175u}, {0x111C5u,0x111C8u}, {0x111CDu,0x111CDu}, {0x111DBu,0x111DBu}, {0x111DDu,0x111DFu}, {0x11238u,0x1123Du}, {0x112A9u,0x112A9u},
    {0x113D4u,0x113D5u}, {0x113D7u,0x113D8u}, {0x1144Bu,0x1144Fu}, {0x1145Au,0x1145Bu}, {0x1145Du,0x1145Du}, {0x114C6u,0x114C6u}, {0x115C1u,0x115D7u},
    {0x11641u,0x11643u}, {0x11660u,0x1166Cu}, {0x116B9u,0x116B9u}, {0x1173Cu,0x1173Eu}, {0x1183Bu,0x1183Bu}, {0x11944u,0x11946u}, {0x119E2u,0x119E2u},
    {0x11A3Fu,0x11A46u}, {0x11A9Au,0x11A9Cu}, {0x11A9Eu,0x11AA2u}, {0x11B00u,0x11B09u}, {0x11BE1u,0x11BE1u}, {0x11C41u,0x11C45u}, {0x11C70u,0x11C71u},
    {0x11EF7u,0x11EF8u}, {0x11F43u,0x11F4Fu}, {0x11FFFu,0x11FFFu}, {0x12470u,0x12474u}, {0x12FF1u,0x12FF2u}, {0x16A6Eu,0x16A6Fu}, {0x16AF5u,0x16AF5u},
    {0x16B37u,0x16B3Bu}, {0x16B44u,0x16B44u}, {0x16D6Du,0x16D6Fu}, {0x16E97u,0x16E9Au}, {0x16FE2u,0x16FE2u}, {0x1BC9Fu,0x1BC9Fu}, {0x1DA87u,0x1DA8Bu},
    {0x1E5FFu,0x1E5FFu}, {0x1E95Eu,0x1E95Fu},
};

static constexpr unicode::CpRange kSymbolRanges[] = {
    {0x24u,0x24u}, {0x2Bu,0x2Bu}, {0x3Cu,0x3Eu}, {0x5Eu,0x5Eu}, {0x60u,0x60u}, {0x7Cu,0x7Cu}, {0x7Eu,0x7Eu},
    {0xA2u,0xA6u}, {0xA8u,0xA9u}, {0xACu,0xACu}, {0xAEu,0xB1u}, {0xB4u,0xB4u}, {0xB8u,0xB8u}, {0xD7u,0xD7u},
    {0xF7u,0xF7u}, {0x2C2u,0x2C5u}, {0x2D2u,0x2DFu}, {0x2E5u,0x2EBu}, {0x2EDu,0x2EDu}, {0x2EFu,0x2FFu}, {0x375u,0x375u},
    {0x384u,0x385u}, {0x3F6u,0x3F6u}, {0x482u,0x482u}, {0x58Du,0x58Fu}, {0x606u,0x608u}, {0x60Bu,0x60Bu}, {0x60Eu,0x60Fu},
    {0x6DEu,0x6DEu}, {0x6E9u,0x6E9u}, {0x6FDu,0x6FEu}, {0x7F6u,0x7F6u}, {0x7FEu,0x7FFu}, {0x888u,0x888u}, {0x9F2u,0x9F3u},
    {0x9FAu,0x9FBu}, {0xAF1u,0xAF1u}, {0xB70u,0xB70u}, {0xBF3u,0xBFAu}, {0xC7Fu,0xC7Fu}, {0xD4Fu,0xD4Fu}, {0xD79u,0xD79u},
    {0xE3Fu,0xE3Fu}, {0xF01u,0xF03u}, {0xF13u,0xF13u}, {0xF15u,0xF17u}, {0xF1Au,0xF1Fu}, {0xF34u,0xF34u}, {0xF36u,0xF36u},
    {0xF38u,0xF38u}, {0xFBEu,0xFC5u}, {0xFC7u,0xFCCu}, {0xFCEu,0xFCFu}, {0xFD5u,0xFD8u}, {0x109Eu,0x109Fu}, {0x1390u,0x1399u},
    {0x166Du,0x166Du}, {0x17DBu,0x17DBu}, {0x1940u,0x1940u}, {0x19DEu,0x19FFu}, {0x1B61u,0x1B6Au}, {0x1B74u,0x1B7Cu}, {0x1FBDu,0x1FBDu},
    {0x1FBFu,0x1FC1u}, {0x1FCDu,0x1FCFu}, {0x1FDDu,0x1FDFu}, {0x1FEDu,0x1FEFu}, {0x1FFDu,0x1FFEu}, {0x2044u,0x2044u}, {0x2052u,0x2052u},
    {0x207Au,0x207Cu}, {0x208Au,0x208Cu}, {0x20A0u,0x20C0u}, {0x2100u,0x2101u}, {0x2103u,0x2106u}, {0x2108u,0x2109u}, {0x2114u,0x2114u},
    {0x2116u,0x2118u}, {0x211Eu,0x2123u}, {0x2125u,0x2125u}, {0x2127u,0x2127u}, {0x2129u,0x2129u}, {0x212Eu,0x212Eu}, {0x213Au,0x213Bu},
    {0x2140u,0x2144u}, {0x214Au,0x214Du}, {0x214Fu,0x214Fu}, {0x218Au,0x218Bu}, {0x2190u,0x2307u}, {0x230Cu,0x2328u}, {0x232Bu,0x2429u},
    {0x2440u,0x244Au}, {0x249Cu,0x24E9u}, {0x2500u,0x2767u}, {0x2794u,0x27C4u}, {0x27C7u,0x27E5u}, {0x27F0u,0x2982u}, {0x2999u,0x29D7u},
    {0x29DCu,0x29FBu}, {0x29FEu,0x2B73u}, {0x2B76u,0x2B95u}, {0x2B97u,0x2BFFu}, {0x2CE5u,0x2CEAu}, {0x2E50u,0x2E51u}, {0x2E80u,0x2E99u},
    {0x2E9Bu,0x2EF3u}, {0x2F00u,0x2FD5u}, {0x2FF0u,0x2FFFu}, {0x3004u,0x3004u}, {0x3012u,0x3013u}, {0x3020u,0x3020u}, {0x3036u,0x3037u},
    {0x303Eu,0x303Fu}, {0x309Bu,0x309Cu}, {0x3190u,0x3191u}, {0x3196u,0x319Fu}, {0x31C0u,0x31E5u}, {0x31EFu,0x31EFu}, {0x3200u,0x321Eu},
    {0x322Au,0x3247u}, {0x3250u,0x3250u}, {0x3260u,0x327Fu}, {0x328Au,0x32B0u}, {0x32C0u,0x33FFu}, {0x4DC0u,0x4DFFu}, {0xA490u,0xA4C6u},
    {0xA700u,0xA716u}, {0xA720u,0xA721u}, {0xA789u,0xA78Au}, {0xA828u,0xA82Bu}, {0xA836u,0xA839u}, {0xAA77u,0xAA79u}, {0xAB5Bu,0xAB5Bu},
    {0xAB6Au,0xAB6Bu}, {0xFB29u,0xFB29u}, {0xFBB2u,0xFBC2u}, {0xFD40u,0xFD4Fu}, {0xFDCFu,0xFDCFu}, {0xFDFCu,0xFDFFu}, {0xFE62u,0xFE62u},
    {0xFE64u,0xFE66u}, {0xFE69u,0xFE69u}, {0xFF04u,0xFF04u}, {0xFF0Bu,0xFF0Bu}, {0xFF1Cu,0xFF1Eu}, {0xFF3Eu,0xFF3Eu}, {0xFF40u,0xFF40u},
    {0xFF5Cu,0xFF5Cu}, {0xFF5Eu,0xFF5Eu}, {0xFFE0u,0xFFE6u}, {0xFFE8u,0xFFEEu}, {0xFFFCu,0xFFFDu}, {0x10137u,0x1013Fu}, {0x10179u,0x10189u},
    {0x1018Cu,0x1018Eu}, {0x10190u,0x1019Cu}, {0x101A0u,0x101A0u}, {0x101D0u,0x101FCu}, {0x10877u,0x10878u}, {0x10AC8u,0x10AC8u}, {0x10D8Eu,0x10D8Fu},
    {0x1173Fu,0x1173Fu}, {0x11FD5u,0x11FF1u}, {0x16B3Cu,0x16B3Fu}, {0x16B45u,0x16B45u}, {0x1BC9Cu,0x1BC9Cu}, {0x1CC00u,0x1CCEFu}, {0x1CD00u,0x1CEB3u},
    {0x1CF50u,0x1CFC3u}, {0x1D000u,0x1D0F5u}, {0x1D100u,0x1D126u}, {0x1D129u,0x1D164u}, {0x1D16Au,0x1D16Cu}, {0x1D183u,0x1D184u}, {0x1D18Cu,0x1D1A9u},
    {0x1D1AEu,0x1D1EAu}, {0x1D200u,0x1D241u}, {0x1D245u,0x1D245u}, {0x1D300u,0x1D356u}, {0x1D6C1u,0x1D6C1u}, {0x1D6DBu,0x1D6DBu}, {0x1D6FBu,0x1D6FBu},
    {0x1D715u,0x1D715u}, {0x1D735u,0x1D735u}, {0x1D74Fu,0x1D74Fu}, {0x1D76Fu,0x1D76Fu}, {0x1D789u,0x1D789u}, {0x1D7A9u,0x1D7A9u}, {0x1D7C3u,0x1D7C3u},
    {0x1D800u,0x1D9FFu}, {0x1DA37u,0x1DA3Au}, {0x1DA6Du,0x1DA74u}, {0x1DA76u,0x1DA83u}, {0x1DA85u,0x1DA86u}, {0x1E14Fu,0x1E14Fu}, {0x1E2FFu,0x1E2FFu},
    {0x1ECACu,0x1ECACu}, {0x1ECB0u,0x1ECB0u}, {0x1ED2Eu,0x1ED2Eu}, {0x1EEF0u,0x1EEF1u}, {0x1F000u,0x1F02Bu}, {0x1F030u,0x1F093u}, {0x1F0A0u,0x1F0AEu},
    {0x1F0B1u,0x1F0BFu}, {0x1F0C1u,0x1F0CFu}, {0x1F0D1u,0x1F0F5u}, {0x1F10Du,0x1F1ADu}, {0x1F1E6u,0x1F202u}, {0x1F210u,0x1F23Bu}, {0x1F240u,0x1F248u},
    {0x1F250u,0x1F251u}, {0x1F260u,0x1F265u}, {0x1F300u,0x1F6D7u}, {0x1F6DCu,0x1F6ECu}, {0x1F6F0u,0x1F6FCu}, {0x1F700u,0x1F776u}, {0x1F77Bu,0x1F7D9u},
    {0x1F7E0u,0x1F7EBu}, {0x1F7F0u,0x1F7F0u}, {0x1F800u,0x1F80Bu}, {0x1F810u,0x1F847u}, {0x1F850u,0x1F859u}, {0x1F860u,0x1F887u}, {0x1F890u,0x1F8ADu},
    {0x1F8B0u,0x1F8BBu}, {0x1F8C0u,0x1F8C1u}, {0x1F900u,0x1FA53u}, {0x1FA60u,0x1FA6Du}, {0x1FA70u,0x1FA7Cu}, {0x1FA80u,0x1FA89u}, {0x1FA8Fu,0x1FAC6u},
    {0x1FACEu,0x1FADCu}, {0x1FADFu,0x1FAE9u}, {0x1FAF0u,0x1FAF8u}, {0x1FB00u,0x1FB92u}, {0x1FB94u,0x1FBEFu},
};

inline uint32_t ascii_lower(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? (cp + ('a' - 'A')) : cp;
}

inline bool is_crlf(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

inline bool is_ascii_letter(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

inline bool is_ascii_punct_ds3(uint32_t cp) {
    return (cp >= '!' && cp <= '/') || (cp >= ':' && cp <= '@') ||
           (cp >= '[' && cp <= '`') || (cp >= '{' && cp <= '~');
}

inline bool is_ds_v3_cjk(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FA5u) || (cp >= 0x3040u && cp <= 0x309Fu) ||
           (cp >= 0x30A0u && cp <= 0x30FFu);
}

inline bool is_ds_llm_cjk(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FA5u) || (cp >= 0x0800u && cp <= 0x4E00u) ||
           (cp >= 0xAC00u && cp <= 0xD7FFu);
}

inline bool is_ds_llm_punct(uint32_t cp) {
    return (cp >= '!' && cp <= '/') || (cp >= ':' && cp <= '~') ||
           (cp >= 0xFF01u && cp <= 0xFF0Fu) || (cp >= 0xFF1Au && cp <= 0xFF5Eu) ||
           (cp >= 0x2018u && cp <= 0x201Fu) || (cp >= 0x3000u && cp <= 0x3002u);
}

inline bool is_ds_llm_letter(uint32_t cp) {
    return unicode::is_letter(cp) && !is_ds_llm_cjk(cp) &&
           !(cp >= 0x0590u && cp <= 0x05FFu) && !(cp >= 0x0600u && cp <= 0x06FFu);
}

inline size_t match_en_contraction(const std::vector<uint32_t> & cpts, size_t i, size_t end_lim, bool case_insens) {
    if (i + 1 >= end_lim || cpts[i] != '\'') { return 0; }
    const uint32_t c1 = case_insens ? ascii_lower(cpts[i + 1]) : cpts[i + 1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { return 2; }
    if (i + 2 < end_lim) {
        const uint32_t c2 = case_insens ? ascii_lower(cpts[i + 2]) : cpts[i + 2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

using RangeVec = std::vector<std::pair<size_t, size_t>>; // [lo, hi) in codepoint indices

void split_ranges_if(
        const std::vector<uint32_t> & cpts,
        RangeVec &                    ranges,
        bool (*pred)(uint32_t),
        size_t                        max_run = 0) {
    RangeVec next;
    next.reserve(ranges.size());
    for (const auto [lo, hi] : ranges) {
        size_t cur = lo;
        size_t plain = lo;
        while (cur < hi) {
            if (pred(cpts[cur])) {
                if (plain < cur) { next.emplace_back(plain, cur); }
                size_t run_end = cur;
                while (run_end < hi && pred(cpts[run_end]) && (max_run == 0 || run_end - cur < max_run)) {
                    ++run_end;
                }
                next.emplace_back(cur, run_end);
                cur = run_end;
                plain = cur;
            } else {
                ++cur;
            }
        }
        if (plain < hi) { next.emplace_back(plain, hi); }
    }
    ranges = std::move(next);
}

void emit_ranges(const std::string & text, const std::vector<size_t> & offs, const RangeVec & ranges, std::vector<std::string> & out) {
    out.reserve(out.size() + ranges.size());
    for (const auto [lo, hi] : ranges) {
        if (hi > lo) { out.emplace_back(text.data() + offs[lo], offs[hi] - offs[lo]); }
    }
}

void split_gpt2_range(const std::vector<uint32_t> & cpts, size_t lo, size_t hi, RangeVec & out) {
    auto is_punct_or_sym = [](uint32_t cp) {
        return !unicode::is_whitespace(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
    };
    size_t i = lo;
    while (i < hi) {
        size_t end = i;
        if (const size_t clen = match_en_contraction(cpts, i, hi, false); clen > 0) {
            end = i + clen;
        } else if (unicode::is_letter(cpts[i]) || (cpts[i] == ' ' && i + 1 < hi && unicode::is_letter(cpts[i + 1]))) {
            end = (cpts[i] == ' ') ? (i + 2) : (i + 1);
            while (end < hi && unicode::is_letter(cpts[end])) { ++end; }
        } else if (unicode::is_number(cpts[i]) || (cpts[i] == ' ' && i + 1 < hi && unicode::is_number(cpts[i + 1]))) {
            end = (cpts[i] == ' ') ? (i + 2) : (i + 1);
            while (end < hi && unicode::is_number(cpts[end])) { ++end; }
        } else if (is_punct_or_sym(cpts[i]) || (cpts[i] == ' ' && i + 1 < hi && is_punct_or_sym(cpts[i + 1]))) {
            end = (cpts[i] == ' ') ? (i + 2) : (i + 1);
            while (end < hi && is_punct_or_sym(cpts[end])) { ++end; }
        } else if (unicode::is_whitespace(cpts[i])) {
            size_t j = i;
            while (j < hi && unicode::is_whitespace(cpts[j])) { ++j; }
            if (j == hi) { end = j; }
            else if (j - i > 1) { end = j - 1; }
            else { end = i + 1; }
        } else {
            end = i + 1;
        }
        out.emplace_back(i, end);
        i = end;
    }
}

// Unified scanner for Qwen2 / Qwen3.5 / Llama3 (matches unicode.cpp:342,630,766).
void split_qwen_llama_range(
        const std::vector<uint32_t> & cpts,
        size_t                        lo,
        size_t                        hi,
        bool                          include_marks,
        size_t                        digit_group,
        RangeVec &                    out) {
    auto is_word_ch = [include_marks](uint32_t cp) {
        return unicode::is_letter(cp) || (include_marks && is_unicode_mark(cp));
    };
    auto is_non_word = [include_marks](uint32_t cp) {
        return !unicode::is_whitespace(cp) && !unicode::is_letter(cp) &&
               !unicode::is_number(cp) && !(include_marks && is_unicode_mark(cp));
    };

    size_t i = lo;
    while (i < hi) {
        size_t end = i;
        if (const size_t clen = match_en_contraction(cpts, i, hi, true); clen > 0) {
            end = i + clen;
        } else if (!(is_crlf(cpts[i]) || unicode::is_number(cpts[i])) &&
                   (is_word_ch(cpts[i]) || (i + 1 < hi && is_word_ch(cpts[i + 1])))) {
            end = i + 1;
            while (end < hi && is_word_ch(cpts[end])) { ++end; }
        } else if (unicode::is_number(cpts[i])) {
            size_t run = 1;
            while (run < digit_group && i + run < hi && unicode::is_number(cpts[i + run])) { ++run; }
            end = i + run;
        } else if (is_non_word(cpts[i]) || (cpts[i] == ' ' && i + 1 < hi && is_non_word(cpts[i + 1]))) {
            end = (cpts[i] == ' ') ? (i + 2) : (i + 1);
            while (end < hi && is_non_word(cpts[end])) { ++end; }
            while (end < hi && is_crlf(cpts[end])) { ++end; }
        } else if (unicode::is_whitespace(cpts[i])) {
            size_t j = i;
            size_t last_crlf = std::string::npos;
            while (j < hi && unicode::is_whitespace(cpts[j])) {
                if (is_crlf(cpts[j])) { last_crlf = j; }
                ++j;
            }
            if (last_crlf != std::string::npos) { end = last_crlf + 1; }
            else if (j == hi) { end = j; }
            else if (j - i > 1) { end = j - 1; }
            else { end = i + 1; }
        } else {
            end = i + 1;
        }
        out.emplace_back(i, end);
        i = end;
    }
}

void split_tekken_range(
        const std::vector<uint32_t> & cpts,
        size_t                        lo,
        size_t                        hi,
        bool                          num3_right,
        RangeVec &                    out,
        bool                          gpt4o_mode = false) {
    auto is_lm = [](uint32_t cp) { return unicode::is_letter(cp) || is_unicode_mark(cp); };
    auto is_not_az_lower = [is_lm](uint32_t cp) { return is_lm(cp) && !(cp >= 'a' && cp <= 'z'); };
    auto is_not_az_upper = [is_lm](uint32_t cp) { return is_lm(cp) && !(cp >= 'A' && cp <= 'Z'); };
    auto is_non_word = [](uint32_t cp) {
        return !unicode::is_whitespace(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
    };

    auto match_word = [&](size_t start) -> size_t {
        size_t p = start;
        if (!is_lm(cpts[p])) {
            if (is_crlf(cpts[p]) || unicode::is_number(cpts[p]) || p + 1 >= hi || !is_lm(cpts[p + 1])) {
                return 0;
            }
            ++p;
        }
        size_t best = 0;
        // Alt 1: not_az_lower* not_az_upper+
        size_t q = p;
        while (q < hi && is_not_az_lower(cpts[q])) { ++q; }
        size_t u = q;
        while (u < hi && is_not_az_upper(cpts[u])) { ++u; }
        if (u > q) {
            best = u;
        } else {
            // Backtrack one or more if greedy not_az_lower consumed valid not_az_upper chars.
            size_t b = q;
            while (b > p && is_not_az_upper(cpts[b - 1])) { --b; }
            if (b < q) { best = q; }
        }
        // Alt 2: not_az_lower+ not_az_upper*
        size_t q2 = p;
        while (q2 < hi && is_not_az_lower(cpts[q2])) { ++q2; }
        if (q2 > p) {
            size_t u2 = q2;
            while (u2 < hi && is_not_az_upper(cpts[u2])) { ++u2; }
            if (u2 > best) { best = u2; }
        }
        return best > start ? (best - start) : 0;
    };

    size_t i = lo;
    while (i < hi) {
        size_t end = i;
        if (const size_t wlen = match_word(i); wlen > 0) {
            end = i + wlen;
            if (gpt4o_mode) { end += match_en_contraction(cpts, end, hi, true); }
            out.emplace_back(i, end);
            i = end;
            continue;
        }
        if (unicode::is_number(cpts[i])) {
            if (gpt4o_mode) {
                end = i + 1;
                while (end < hi && (end - i) < 3 && unicode::is_number(cpts[end])) { ++end; }
                out.emplace_back(i, end);
                i = end;
                continue;
            }
            if (!num3_right) {
                end = i + 1;
                out.emplace_back(i, end);
                i = end;
                continue;
            }
            size_t d_end = i;
            while (d_end < hi && unicode::is_number(cpts[d_end])) { ++d_end; }
            const size_t rem = (d_end - i) % 3;
            size_t cur = i;
            if (rem > 0) { out.emplace_back(cur, cur + rem); cur += rem; }
            while (cur < d_end) { out.emplace_back(cur, cur + 3); cur += 3; }
            i = d_end;
            continue;
        }
        if (is_non_word(cpts[i]) || (cpts[i] == ' ' && i + 1 < hi && is_non_word(cpts[i + 1]))) {
            end = (cpts[i] == ' ') ? (i + 2) : (i + 1);
            while (end < hi && is_non_word(cpts[end])) { ++end; }
            while (end < hi && (is_crlf(cpts[end]) || cpts[end] == '/')) { ++end; }
        } else if (unicode::is_whitespace(cpts[i])) {
            size_t j = i;
            size_t last_crlf = std::string::npos;
            while (j < hi && unicode::is_whitespace(cpts[j])) {
                if (is_crlf(cpts[j])) { last_crlf = j; }
                ++j;
            }
            if (last_crlf != std::string::npos) { end = last_crlf + 1; }
            else if (j == hi) { end = j; }
            else if (j - i > 1) { end = j - 1; }
            else { end = i + 1; }
        } else {
            end = i + 1;
        }
        out.emplace_back(i, end);
        i = end;
    }
}

void split_ds_v3_range(const std::vector<uint32_t> & cpts, size_t lo, size_t hi, RangeVec & out) {
    auto is_lm = [](uint32_t cp) { return unicode::is_letter(cp) || is_unicode_mark(cp); };
    auto is_ps = [](uint32_t cp) { return is_unicode_punct(cp) || is_unicode_symbol(cp); };
    size_t i = lo;
    while (i < hi) {
        size_t end = i;
        if (is_ascii_punct_ds3(cpts[i]) && i + 1 < hi && is_ascii_letter(cpts[i + 1])) {
            end = i + 2;
            while (end < hi && is_ascii_letter(cpts[end])) { ++end; }
        } else if (!(is_crlf(cpts[i]) || unicode::is_letter(cpts[i]) || is_ps(cpts[i])) &&
                   i + 1 < hi && is_lm(cpts[i + 1])) {
            end = i + 2;
            while (end < hi && is_lm(cpts[end])) { ++end; }
        } else if (is_lm(cpts[i])) {
            end = i + 1;
            while (end < hi && is_lm(cpts[end])) { ++end; }
        } else if (is_ps(cpts[i]) || (cpts[i] == ' ' && i + 1 < hi && is_ps(cpts[i + 1]))) {
            end = (cpts[i] == ' ') ? (i + 2) : (i + 1);
            while (end < hi && is_ps(cpts[end])) { ++end; }
            while (end < hi && is_crlf(cpts[end])) { ++end; }
        } else if (unicode::is_whitespace(cpts[i])) {
            size_t j = i;
            size_t last_crlf = std::string::npos;
            while (j < hi && unicode::is_whitespace(cpts[j])) {
                if (is_crlf(cpts[j])) { last_crlf = j; }
                ++j;
            }
            if (last_crlf != std::string::npos) { end = last_crlf + 1; }
            else if (j == hi) { end = j; }
            else if (j - i > 1) { end = j - 1; }
            else { end = i + 1; }
        } else {
            end = i + 1;
        }
        out.emplace_back(i, end);
        i = end;
    }
}

void split_opt_ws_class(
        const std::vector<uint32_t> & cpts,
        RangeVec &                    ranges,
        bool (*pred)(uint32_t)) {
    RangeVec next;
    next.reserve(ranges.size());
    for (const auto [lo, hi] : ranges) {
        size_t cur = lo;
        size_t plain = lo;
        while (cur < hi) {
            const bool opt_ws = unicode::is_whitespace(cpts[cur]) && (cur + 1 < hi) && pred(cpts[cur + 1]);
            if (pred(cpts[cur]) || opt_ws) {
                if (plain < cur) { next.emplace_back(plain, cur); }
                size_t run_end = opt_ws ? (cur + 2) : (cur + 1);
                while (run_end < hi && pred(cpts[run_end])) { ++run_end; }
                next.emplace_back(cur, run_end);
                cur = run_end;
                plain = cur;
            } else {
                ++cur;
            }
        }
        if (plain < hi) { next.emplace_back(plain, hi); }
    }
    ranges = std::move(next);
}

void pretokenize_deepseek_llm(const std::string & text, std::vector<std::string> & out) {
    std::vector<uint32_t> cpts;
    std::vector<size_t> offs;
    decode_utf8_with_offsets(text, cpts, offs);
    RangeVec ranges = {{0, cpts.size()}};
    split_ranges_if(cpts, ranges, is_crlf, 1);
    split_opt_ws_class(cpts, ranges, is_ds_llm_letter);
    split_opt_ws_class(cpts, ranges, is_ds_llm_punct);
    // Trailing whitespace \s+$
    RangeVec next;
    for (const auto [lo, hi] : ranges) {
        size_t end_non_ws = hi;
        while (end_non_ws > lo && unicode::is_whitespace(cpts[end_non_ws - 1])) { --end_non_ws; }
        if (end_non_ws > lo) { next.emplace_back(lo, end_non_ws); }
        if (end_non_ws < hi) { next.emplace_back(end_non_ws, hi); }
    }
    ranges = std::move(next);
    split_ranges_if(cpts, ranges, is_ds_llm_cjk);
    split_ranges_if(cpts, ranges, unicode::is_number);
    emit_ranges(text, offs, ranges, out);
}

void pretokenize_deepseek_coder(const std::string & text, std::vector<std::string> & out) {
    std::vector<uint32_t> cpts;
    std::vector<size_t> offs;
    decode_utf8_with_offsets(text, cpts, offs);
    RangeVec ranges = {{0, cpts.size()}};
    split_ranges_if(cpts, ranges, is_crlf, 1);
    split_opt_ws_class(cpts, ranges, unicode::is_letter);
    split_opt_ws_class(cpts, ranges, is_unicode_punct);
    split_ranges_if(cpts, ranges, is_ds_llm_cjk);
    split_ranges_if(cpts, ranges, unicode::is_number, 1);
    emit_ranges(text, offs, ranges, out);
}

void pretokenize_default_bpe(const std::string & text, std::vector<std::string> & out) {
    std::vector<uint32_t> cpts;
    std::vector<size_t> offs;
    decode_utf8_with_offsets(text, cpts, offs);
    auto is_def_punct = [](uint32_t cp) {
        return is_unicode_punct(cp) || cp == '$' || cp == '+' || cp == '<' ||
               cp == '=' || cp == '>' || cp == '^' || cp == '~' || cp == '|';
    };
    RangeVec ranges = {{0, cpts.size()}};
    split_ranges_if(cpts, ranges, is_def_punct);
    RangeVec pass2;
    for (const auto [lo, hi] : ranges) { split_gpt2_range(cpts, lo, hi, pass2); }
    split_ranges_if(cpts, pass2, unicode::is_number);
    auto is_ascii_digit = [](uint32_t cp) { return cp >= '0' && cp <= '9'; };
    split_ranges_if(cpts, pass2, is_ascii_digit, 3);
    emit_ranges(text, offs, pass2, out);
}

void pretokenize_bloom(const std::string & text, std::vector<std::string> & out) {
    std::vector<uint32_t> cpts;
    std::vector<size_t> offs;
    decode_utf8_with_offsets(text, cpts, offs);
    auto is_stop = [](uint32_t cp) {
        if (unicode::is_whitespace(cp)) { return true; }
        switch (cp) {
            case '.': case ',': case '!': case '?':
            case 0x2026u: case 0x3002u: case 0xFF0Cu: case 0x3001u:
            case 0x0964u: case 0x06D4u: case 0x060Cu: case ')':
                return true;
            default:
                return false;
        }
    };
    RangeVec ranges;
    size_t i = 0;
    while (i < cpts.size()) {
        size_t j = i;
        if (cpts[j] == ' ' && j + 1 < cpts.size() && !is_stop(cpts[j + 1])) { ++j; }
        if (!is_stop(cpts[j])) {
            while (j < cpts.size() && !is_stop(cpts[j])) { ++j; }
            ranges.emplace_back(i, j);
        }
        i = (j > i) ? j : (i + 1);
    }
    emit_ranges(text, offs, ranges, out);
}

void pretokenize_newlines_only(const std::string & text, std::vector<std::string> & out) {
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const bool nl = (text[i] == '\n');
        size_t j = i + 1;
        while (j < n && (text[j] == '\n') == nl) { ++j; }
        out.emplace_back(text.data() + i, j - i);
        i = j;
    }
}

} // namespace

bool is_unicode_mark(uint32_t cp) {
    return (cp >= 0x300u) && unicode::in_ranges(kMarkRanges, cp);
}

bool is_unicode_punct(uint32_t cp) {
    return unicode::in_ranges(kPunctRanges, cp);
}

bool is_unicode_symbol(uint32_t cp) {
    return unicode::in_ranges(kSymbolRanges, cp);
}

bool resolve_bpe_pre_kind(
        const std::string & pre_name,
        PreKind &           out_pre,
        bool &              out_ignore_merges,
        bool &              out_add_bos,
        bool &              out_clean_spaces,
        bool &              out_escape_ws,
        bool &              out_raw_utf8,
        bool &              out_bos_null,
        MetaspacePrepend &  out_prepend) {
    out_ignore_merges = false;
    out_add_bos       = false;
    out_clean_spaces  = true;
    out_escape_ws     = false;
    out_raw_utf8      = false;
    out_bos_null      = false;
    out_prepend       = MetaspacePrepend::Never;

    if (pre_name.empty() || pre_name == "default" || pre_name == "falcon") {
        out_pre = PreKind::Default;
    } else if (pre_name == "qwen2" || pre_name == "deepseek-r1-qwen" || pre_name == "kormo" ||
               pre_name == "f2llmv2" || pre_name == "domyn-edge" ||
               pre_name == "bailingmoe" || pre_name == "bailingmoe2") {
        out_pre = PreKind::Qwen2;
        out_clean_spaces = false;
    } else if (pre_name == "stablelm2" || pre_name == "hunyuan" || pre_name == "solar-open") {
        out_pre = PreKind::Qwen2;
        out_clean_spaces = (pre_name == "stablelm2");
    } else if (pre_name == "megrez") {
        out_pre = PreKind::Qwen2;
    } else if (pre_name == "qwen35") {
        out_pre = PreKind::Qwen35;
        out_clean_spaces = false;
    } else if (pre_name == "qwen4") {
        out_pre = PreKind::Qwen35;
        out_ignore_merges = true;
        out_clean_spaces = false;
    } else if (pre_name == "llama3" || pre_name == "llama-v3" || pre_name == "llama-bpe" ||
               pre_name == "falcon3" || pre_name == "falcon-h1" || pre_name == "midm-2.0" ||
               pre_name == "jina-v5-nano") {
        out_pre = PreKind::Llama3;
        out_ignore_merges = true;
        out_add_bos = true;
    } else if (pre_name == "lfm2") {
        out_pre = PreKind::Llama3;
        out_ignore_merges = true;
        out_add_bos = true;
        out_clean_spaces = false;
    } else if (pre_name == "dbrx" || pre_name == "smaug-bpe") {
        out_pre = PreKind::Llama3;
        out_clean_spaces = (pre_name == "smaug-bpe");
    } else if (pre_name == "chatglm-bpe" || pre_name == "glm4" || pre_name == "glm5") {
        out_pre = PreKind::ChatGlm4;
        out_bos_null = true;
        out_clean_spaces = false;
        out_ignore_merges = (pre_name != "chatglm-bpe");
    } else if (pre_name == "tekken" || pre_name == "pixtral") {
        out_pre = PreKind::Tekken;
        out_clean_spaces = false;
        out_ignore_merges = true;
        out_add_bos = true;
    } else if (pre_name == "tekken-num3") {
        out_pre = PreKind::TekkenNum3;
        out_clean_spaces = false;
        out_ignore_merges = true;
        out_add_bos = true;
    } else if (pre_name == "deepseek-llm") {
        out_pre = PreKind::DeepseekLlm;
        out_clean_spaces = false;
    } else if (pre_name == "deepseek-coder") {
        out_pre = PreKind::DeepseekCoder;
        out_clean_spaces = false;
    } else if (pre_name == "deepseek-v3" || pre_name == "hunyuan-dense" ||
               pre_name == "joyai-llm" || pre_name == "hy_v4") {
        out_pre = PreKind::DeepseekV3;
        out_clean_spaces = false;
    } else if (pre_name == "smollm" || pre_name == "command-r" || pre_name == "mellum2") {
        out_pre = PreKind::Smollm;
        out_clean_spaces = false;
    } else if (pre_name == "starcoder" || pre_name == "refact" || pre_name == "codeshell" ||
               pre_name == "exaone" || pre_name == "minerva-7b") {
        out_pre = PreKind::Smollm;
    } else if (pre_name == "olmo") {
        out_pre = PreKind::Olmo;
    } else if (pre_name == "gpt-2" || pre_name == "gpt2" || pre_name == "phi-2" || pre_name == "mpt" ||
               pre_name == "jais" || pre_name == "jina-es" || pre_name == "jina-de" ||
               pre_name == "gigachat" || pre_name == "jina-v2-es" || pre_name == "jina-v2-de" ||
               pre_name == "a.x-4.0" || pre_name == "mellum" || pre_name == "modern-bert" ||
               pre_name == "trillion" || pre_name == "granite-docling" || pre_name == "exaone4") {
        out_pre = PreKind::Gpt2;
        out_clean_spaces = !(pre_name == "trillion" || pre_name == "granite-docling" || pre_name == "exaone4");
    } else if (pre_name == "gemma4" || pre_name == "sarvam-moe" ||
               pre_name == "domyn-small" || pre_name == "granite-embed-multi-311m") {
        out_pre = PreKind::Gemma4;
        out_escape_ws = true;
        out_raw_utf8 = true;
        out_clean_spaces = (pre_name == "domyn-small");
    } else if (pre_name == "bloom") {
        out_pre = PreKind::Bloom;
    } else if (pre_name == "gpt-4o" || pre_name == "llama4" || pre_name == "minimax-m2") {
        out_pre = PreKind::Gpt4o;
        out_clean_spaces = false; // llama-vocab.cpp:2678-2683
    } else if (pre_name == "inkling2") {
        out_pre = PreKind::Gpt4o;
        out_bos_null = true;
        out_clean_spaces = false;
        out_ignore_merges = true; // llama-vocab.cpp:2685-2690
    } else if (pre_name == "mmbert") {
        out_pre = PreKind::Gemma4;
        out_escape_ws = true;
        out_raw_utf8 = true;
        out_prepend = MetaspacePrepend::Always;
    } else if (pre_name == "kimi-k2") {
        out_pre = PreKind::KimiK2;
        out_clean_spaces = false;
    } else {
        return false;
    }
    return true;
}

void pretokenize_family(
        PreKind                    pre,
        const std::string &        text,
        bool                       add_space_prefix,
        std::vector<std::string> & out_words) {
    if (text.empty()) { return; }
    if (pre == PreKind::Gemma4) {
        if (add_space_prefix) {
            std::string prefixed;
            prefixed.reserve(text.size() + 3);
            if (text.compare(0, 3, kEscapedSpace) != 0) {
                prefixed.append(kEscapedSpace);
            }
            prefixed.append(text);
            pretokenize_newlines_only(prefixed, out_words);
        } else {
            pretokenize_newlines_only(text, out_words);
        }
        return;
    }
    if (pre == PreKind::Default)       { pretokenize_default_bpe(text, out_words); return; }
    if (pre == PreKind::Bloom)         { pretokenize_bloom(text, out_words); return; }
    if (pre == PreKind::DeepseekLlm)   { pretokenize_deepseek_llm(text, out_words); return; }
    if (pre == PreKind::DeepseekCoder) { pretokenize_deepseek_coder(text, out_words); return; }

    std::vector<uint32_t> cpts;
    std::vector<size_t> offs;
    decode_utf8_with_offsets(text, cpts, offs);
    RangeVec ranges;

    switch (pre) {
        case PreKind::Qwen2:
            split_qwen_llama_range(cpts, 0, cpts.size(), false, 1, ranges);
            break;
        case PreKind::Qwen35:
            split_qwen_llama_range(cpts, 0, cpts.size(), true, 1, ranges);
            break;
        case PreKind::Llama3:
        case PreKind::ChatGlm4:
            split_qwen_llama_range(cpts, 0, cpts.size(), false, 3, ranges);
            break;
        case PreKind::Smollm: {
            RangeVec digits = {{0, cpts.size()}};
            split_ranges_if(cpts, digits, unicode::is_number, 1);
            for (const auto [lo, hi] : digits) { split_gpt2_range(cpts, lo, hi, ranges); }
            break;
        }
        case PreKind::Olmo:
        case PreKind::Gpt2:
            split_gpt2_range(cpts, 0, cpts.size(), ranges);
            break;
        case PreKind::Tekken:
            split_tekken_range(cpts, 0, cpts.size(), false, ranges);
            break;
        case PreKind::TekkenNum3:
            split_tekken_range(cpts, 0, cpts.size(), true, ranges);
            break;
        case PreKind::Gpt4o:
            split_tekken_range(cpts, 0, cpts.size(), false, ranges, true);
            break;
        case PreKind::KimiK2: {
            // Exact match to llama.cpp unicode_regex_split_custom_kimi_k2 (unicode.cpp:933-1101).
            auto is_han = [](uint32_t cp) -> bool {
                return (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
                       (cp >= 0x20000u && cp <= 0x2A6DFu) || (cp >= 0x2A700u && cp <= 0x2B73Fu) ||
                       (cp >= 0x2B740u && cp <= 0x2B81Fu) || (cp >= 0x2B820u && cp <= 0x2CEAFu) ||
                       (cp >= 0x2CEB0u && cp <= 0x2EBEFu) || (cp >= 0xF900u && cp <= 0xFAFFu) ||
                       (cp >= 0x2F800u && cp <= 0x2FA1Fu);
            };
            const size_t n = cpts.size();
            auto get_cp = [&](size_t p) -> uint32_t { return p < n ? cpts[p] : 0xFFFFFFFFu; };
            size_t pos = 0;
            while (pos < n) {
                const uint32_t cp = cpts[pos];
                if (is_han(cp)) {
                    const size_t ini = pos;
                    while (pos < n && is_han(cpts[pos])) { ++pos; }
                    ranges.push_back({ini, pos});
                    continue;
                }
                const bool cur_non_han_l = unicode::is_letter(cp) && !is_han(cp);
                const bool cur_lead_ok = !is_crlf(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
                if (cur_non_han_l || (cur_lead_ok && pos + 1 < n && unicode::is_letter(cpts[pos + 1]) && !is_han(cpts[pos + 1]))) {
                    const size_t ini = pos;
                    if (cur_lead_ok) { ++pos; }
                    while (pos < n && unicode::is_letter(cpts[pos]) && !is_han(cpts[pos])) { ++pos; }
                    pos += match_en_contraction(cpts, pos, n, true);
                    ranges.push_back({ini, pos});
                    continue;
                }
                if (unicode::is_number(cp)) {
                    size_t ini = pos;
                    while (pos < n && unicode::is_number(cpts[pos])) {
                        if (++pos - ini >= 3) {
                            ranges.push_back({ini, pos});
                            ini = pos;
                        }
                    }
                    if (pos > ini) { ranges.push_back({ini, pos}); }
                    continue;
                }
                const size_t p2_idx = (cp == ' ') ? (pos + 1) : pos;
                if (p2_idx < n && !unicode::is_whitespace(cpts[p2_idx]) &&
                    !unicode::is_letter(cpts[p2_idx]) && !unicode::is_number(cpts[p2_idx])) {
                    const size_t ini = pos;
                    pos = p2_idx;
                    while (pos < n && !unicode::is_whitespace(cpts[pos]) &&
                           !unicode::is_letter(cpts[pos]) && !unicode::is_number(cpts[pos])) { ++pos; }
                    while (pos < n && is_crlf(cpts[pos])) { ++pos; }
                    ranges.push_back({ini, pos});
                    continue;
                }
                size_t ws = 0, last_nl = 0;
                while (pos + ws < n && unicode::is_whitespace(cpts[pos + ws])) {
                    if (is_crlf(cpts[pos + ws])) { last_nl = pos + ws + 1; }
                    ++ws;
                }
                if (last_nl > 0) {
                    ranges.push_back({pos, last_nl});
                    pos = last_nl;
                    continue;
                }
                if (ws > 1 && get_cp(pos + ws) != 0xFFFFFFFFu) {
                    ranges.push_back({pos, pos + ws - 1});
                    pos += ws - 1;
                    continue;
                }
                if (ws > 0) {
                    ranges.push_back({pos, pos + ws});
                    pos += ws;
                    continue;
                }
                ranges.push_back({pos, pos + 1});
                ++pos;
            }
            break;
        }
        case PreKind::DeepseekV3: {
            RangeVec r = {{0, cpts.size()}};
            split_ranges_if(cpts, r, unicode::is_number, 3);
            split_ranges_if(cpts, r, is_ds_v3_cjk);
            for (const auto [lo, hi] : r) { split_ds_v3_range(cpts, lo, hi, ranges); }
            break;
        }
        default:
            split_qwen_llama_range(cpts, 0, cpts.size(), false, 1, ranges);
            break;
    }
    emit_ranges(text, offs, ranges, out_words);
}

} // namespace zwaan::native::detail
