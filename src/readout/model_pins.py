"""Pinned public model files. Weights are downloaded, not shipped in the zip."""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class PinnedFile:
    relpath: str
    url: str
    sha256: str
    size: int
    engine: str


@dataclass(frozen=True)
class EngineNotice:
    engine: str
    label: str
    license: str
    repo_url: str
    gated: bool = False
    non_commercial: bool = False


PHONON_REVISION = '92741c5b07d085ff840e26fea8ce43110b87852f'
PHONON13_REVISION = 'fb260bbbc18775db0b85c2b736fa03b855787e84'
PHONON40_REVISION = 'fa0a6254060d144705ae14717075f287a2472001'
KITTEN_REVISION = '8e89ae2a718ee4bb893c67d67657e520e6112faf'
VOICES_REVISION = 'da6c9ec0d47be8df5c87c730a3aa97187f3229c3'

# Non-commercial / gated engines that are never downloaded automatically.
ENGINE_NOTICES: dict[str, EngineNotice] = {
    'phonon13': EngineNotice(
        engine='phonon13',
        label='Phonon 13.3M',
        license='CC BY-NC 4.0 (non-commercial use only)',
        repo_url='https://huggingface.co/gradium/phonon-13.3m-en',
        gated=True,
        non_commercial=True,
    ),
    'phonon40': EngineNotice(
        engine='phonon40',
        label='Phonon 40M',
        license='CC BY-NC 4.0 (non-commercial use only)',
        repo_url='https://huggingface.co/gradium/phonon-40m-en',
        gated=True,
        non_commercial=True,
    ),
}
OPTIONAL_ENGINES: frozenset[str] = frozenset(ENGINE_NOTICES)
PUBLIC_ENGINES: tuple[str, ...] = ('phonon', 'kokoro', 'kitten')


def engine_notice(engine: str) -> EngineNotice | None:
    return ENGINE_NOTICES.get(engine)


def format_engine_notice(engine: str) -> str | None:
    notice = ENGINE_NOTICES.get(engine)
    if notice is None:
        return None
    parts = [
        f'{notice.label} is released under {notice.license} and is not downloaded automatically.',
    ]
    if notice.gated:
        parts.append(
            f'To use it, accept the license at {notice.repo_url} and either set HF_TOKEN '
            'before downloading, or download the model files manually and use '
            '"Models -> Import model files from folder...".'
        )
    return '\n\n'.join(parts)
# voices.jsonl at VOICES_REVISION. English rows become voices.en.jsonl (the 1.1.0 catalog).
VOICES_JSONL_RELPATH = 'phonon/voices.jsonl'
VOICES_JSONL_SHA256 = '874f34998ce581b94f2b8912aa015639f52b5fd62eba3ba11e1b64dcaed7d802'
VOICES_JSONL_SIZE = 33407
VOICE_CATALOG_RELPATH = 'phonon/voices.en.jsonl'
VOICE_CATALOG_SHA256 = '6156d80ef42d39e394ec02208a2663f292538d0301aa113310d374f828738522'
VOICE_CATALOG_SIZE = 12934
VOICE_CATALOG_COUNT = 37
FILES: tuple[PinnedFile, ...] = (
    PinnedFile('phonon/model.q8.gguf', 'https://huggingface.co/gradium/phonon-31m-en/resolve/92741c5b07d085ff840e26fea8ce43110b87852f/model.q8.gguf', 'a7d9aad2cd6dc66473f24a08bc6d2939030ef4d751ef82349361fbef3272dbae', 64512352, 'phonon'),
    PinnedFile('phonon/config.json', 'https://huggingface.co/gradium/phonon-31m-en/resolve/92741c5b07d085ff840e26fea8ce43110b87852f/config.json', 'b5d0f88353638370d94035b7d73d7d6577c0554d78f8d7ecfd40490aae39ae85', 4634, 'phonon'),
    PinnedFile('phonon/tokenizer.json', 'https://huggingface.co/gradium/phonon-31m-en/resolve/92741c5b07d085ff840e26fea8ce43110b87852f/tokenizer.json', '691a00068fa7b989f2f3e5ae5daa2d1a5bb319f2d5360deafcfb19a8bb6e7936', 277967, 'phonon'),
    PinnedFile('phonon/tokenizer.model', 'https://huggingface.co/gradium/phonon-31m-en/resolve/92741c5b07d085ff840e26fea8ce43110b87852f/tokenizer.model', '82e4572006d64d483317074c22c368e87779640b6f3a9dcd07b7caae32b030ce', 65045, 'phonon'),
    PinnedFile('phonon/default-voice.safetensors', 'https://huggingface.co/gradium/phonon-31m-en/resolve/92741c5b07d085ff840e26fea8ce43110b87852f/default-voice.safetensors', 'dc537478eaadc1a5257fcda2e3501ab81e14c111a5d95a5838f350db2afd0f1a', 256136, 'phonon'),
    PinnedFile('phonon/voices.jsonl', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices.jsonl', '874f34998ce581b94f2b8912aa015639f52b5fd62eba3ba11e1b64dcaed7d802', 33407, 'phonon'),
    PinnedFile('phonon/voices/NbpkqMVS3CJeq2j8.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/NbpkqMVS3CJeq2j8.safetensors', '97c7f8c253413574406ab80dd23f49c3ebb2517163b00a9bf86b9c4cf43e7e23', 256136, 'phonon'),
    PinnedFile('phonon/voices/NIWIOv5vTi5eRMj8.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/NIWIOv5vTi5eRMj8.safetensors', '444378eb06b7c492b86e8fc7d13e4db1a3c0cf3e68891a960bf6f0a41a13ef35', 256136, 'phonon'),
    PinnedFile('phonon/voices/vjFyp2BcCyTlUmYb.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/vjFyp2BcCyTlUmYb.safetensors', '958ea94da14f46dd48c7f64adac11ed2ad2aa45f7ccd165dfebab5272664402e', 256136, 'phonon'),
    PinnedFile('phonon/voices/4SZHfMpw-p46Ywgs.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/4SZHfMpw-p46Ywgs.safetensors', '6b3da6e2d796a20c51af892c482bd6509fb88267a221aff83c870843dee2a123', 256136, 'phonon'),
    PinnedFile('phonon/voices/bXwrkHhURL1VFJdG.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/bXwrkHhURL1VFJdG.safetensors', 'a879938aa9a2df0a8220bdadef88137929f71e887bd91e7db205bd5fa11661d2', 256136, 'phonon'),
    PinnedFile('phonon/voices/nGzMHMPAWGaJFHOo.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/nGzMHMPAWGaJFHOo.safetensors', 'a0c3dcb91b2247eca56536be9ae8e8becc1c807b1136c5fe101552d6a155b24a', 256136, 'phonon'),
    PinnedFile('phonon/voices/LMDIYE0Oa377Qh6Z.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/LMDIYE0Oa377Qh6Z.safetensors', '45c582673cb20edb04ddcca2b5a8865ddfb0a82599efadb269021e87d20fbdd4', 256136, 'phonon'),
    PinnedFile('phonon/voices/40QrMVgAxFiUnP9f.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/40QrMVgAxFiUnP9f.safetensors', '0de1098d1051686a138d068e83ff09deb5053328bc74ec9541a1fdb90bfc24da', 256136, 'phonon'),
    PinnedFile('phonon/voices/0zLApsZfVLLNaEGl.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/0zLApsZfVLLNaEGl.safetensors', 'dc1341c8937af5534e6bbcc5c0fc5e7c10312229b59061228074f93683fe2261', 256136, 'phonon'),
    PinnedFile('phonon/voices/_6Aslh2DxfmnRLmP.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/_6Aslh2DxfmnRLmP.safetensors', 'beae9e4030efce0a935fcb0f807dc0784d598bcaa87ad4aacb047436b1eaa411', 256136, 'phonon'),
    PinnedFile('phonon/voices/qIxlZ7Ei8KvWlyQH.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/qIxlZ7Ei8KvWlyQH.safetensors', '6e04b84d3ae8751b22bca0a4f63936f9cb648f4f2182b2d0788071ea1c0b68a1', 256136, 'phonon'),
    PinnedFile('phonon/voices/d9XCyhjo4JhkHF1d.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/d9XCyhjo4JhkHF1d.safetensors', 'eab20e4f159b48cfbc01b1885804e24f681f80e7a64f909182763a4e3361bee8', 256136, 'phonon'),
    PinnedFile('phonon/voices/6PWnV0Nq4wu7RVBT.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/6PWnV0Nq4wu7RVBT.safetensors', '56494ee67d533ad227ff0dfd0b1c13ff5aa91f1ad6e596e66c2986ba3005e844', 256136, 'phonon'),
    PinnedFile('phonon/voices/GgfEkEJtxZR7gnpy.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/GgfEkEJtxZR7gnpy.safetensors', 'eb3cd47418349e618408c16bea7153988b3ad04b41a6033039dd474a9a4dcd23', 256136, 'phonon'),
    PinnedFile('phonon/voices/uem82D50GRv2Dwma.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/uem82D50GRv2Dwma.safetensors', 'd41a8f01d6e33450f1ce062d332914da10beee99e585dab531750706f187c48a', 256136, 'phonon'),
    PinnedFile('phonon/voices/y9bQqIDnyxwqK01t.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/y9bQqIDnyxwqK01t.safetensors', '21eade9d83b2e66b9364e1b6cd999a3a6704c000a71f27f34e05ace5cdfd58bb', 256136, 'phonon'),
    PinnedFile('phonon/voices/gDT1nz7Ie36ZhL-C.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/gDT1nz7Ie36ZhL-C.safetensors', '1980ab3c35fa98a25b5f3b5e643fd852e14ca8a12a4a26b06aaf1abf2a8c68b1', 256136, 'phonon'),
    PinnedFile('phonon/voices/m9MxpY6IUGXtWp76.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/m9MxpY6IUGXtWp76.safetensors', 'a906ebf17e43fded12b3d6bd077abb2df33bc86eff51c1beeb82e5d416527db3', 256136, 'phonon'),
    PinnedFile('phonon/voices/X6NceqF285Gr04gb.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/X6NceqF285Gr04gb.safetensors', '4de75497fff3030168e8aa6dca23ffeb332b1bc8c25d0bf3507ceadac953ae9c', 256136, 'phonon'),
    PinnedFile('phonon/voices/YyKcxPG7iIgS3jsK.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/YyKcxPG7iIgS3jsK.safetensors', '3169d74b47a54d1eb15e4c243f56393abe9fe90c7e1c308ecf96ee67618b152a', 256136, 'phonon'),
    PinnedFile('phonon/voices/zUCxzrOrugTSis03.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/zUCxzrOrugTSis03.safetensors', 'ff1d0735b8b45710462b1d1f846da040f970c6eb62c7c2f36dbfb8e5bde74f1e', 256136, 'phonon'),
    PinnedFile('phonon/voices/JOW0vchyswkQUMDS.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/JOW0vchyswkQUMDS.safetensors', 'cc9ac1107b0ffce282374a19beb7bfa95847724e6b7afbac991b4ae4277d5e6d', 256136, 'phonon'),
    PinnedFile('phonon/voices/dME3IWyZBvmh1n1q.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/dME3IWyZBvmh1n1q.safetensors', '09ab315c7f4b72b4d71e66cb756184cedfb1f14d222d096e115bf95bfe7b29dc', 256136, 'phonon'),
    PinnedFile('phonon/voices/Zn7g6NxLqXlJb7Qi.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/Zn7g6NxLqXlJb7Qi.safetensors', 'baea0ea9506f3237a5ebfc61afb7c72dbd189c5603b199ef42fbb00dbda379e0', 256136, 'phonon'),
    PinnedFile('phonon/voices/gfP44RlHwr2kEwk7.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/gfP44RlHwr2kEwk7.safetensors', 'bcc207a73b7885e45b49ab633d3377a10158292e3a7cef9cd6764ad107f1cb9b', 256136, 'phonon'),
    PinnedFile('phonon/voices/xPDpsV3F592srkjA.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/xPDpsV3F592srkjA.safetensors', 'a09f615b0084980ebc4076d71550bf73ccd8d4df076bbbee4a9beb523a1379d9', 256136, 'phonon'),
    PinnedFile('phonon/voices/nOykTmcH9ydsGGIc.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/nOykTmcH9ydsGGIc.safetensors', '2ff2db91e70648623df8d42c0dcd7c336b2f14cb4362d602a20f292a4d862154', 256136, 'phonon'),
    PinnedFile('phonon/voices/lX3LavMNdlIbgEHH.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/lX3LavMNdlIbgEHH.safetensors', 'd3f9429205e5906dcd3c78edaf7c9d5148c7e389e34c82c86f72f154adb5d923', 256136, 'phonon'),
    PinnedFile('phonon/voices/dGyGDKo2osj7h3s7.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/dGyGDKo2osj7h3s7.safetensors', '83900e020c14946426614c6553c5a138ba6277e1aaa69832223bd0f0f8b73893', 256136, 'phonon'),
    PinnedFile('phonon/voices/cXoIXJ2llS8S0WOW.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/cXoIXJ2llS8S0WOW.safetensors', 'a05944e4c69d61d10d66f689175ba0b081930df2d77b22f04d00ac40d3d69ecb', 256136, 'phonon'),
    PinnedFile('phonon/voices/GXaSqMEmOg12OIYb.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/GXaSqMEmOg12OIYb.safetensors', 'bfa37bac98aefbb9de80f792c47d01a0f9e3b94e73776169040c249c8b722759', 256136, 'phonon'),
    PinnedFile('phonon/voices/xO8xQo3BrB8FuI6J.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/xO8xQo3BrB8FuI6J.safetensors', '63ab4b15427844a804480a1603774262e8903dee33cb279e2749860dbfaedd10', 256136, 'phonon'),
    PinnedFile('phonon/voices/cYtsRSxV5q9IMehn.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/cYtsRSxV5q9IMehn.safetensors', 'b30fa847686ec1eb6be8c5bea4b6a5c5076ea66c3ff053cf98210a155d8aad1e', 256136, 'phonon'),
    PinnedFile('phonon/voices/gSgG5Tor0GPEnqzC.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/gSgG5Tor0GPEnqzC.safetensors', 'a83430cc022b85c83753f859f9e44f406651646dab994fced8ef7a9a88005971', 256136, 'phonon'),
    PinnedFile('phonon/voices/NIWoEurJHMJjyUTe.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/NIWoEurJHMJjyUTe.safetensors', 'bc8a8fcb95bb4f32d2d4376aa69d81b186b3ba2f8e9b6cb6a403b2b194590e85', 256136, 'phonon'),
    PinnedFile('phonon/voices/y2eiKxtQo2B67deU.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/y2eiKxtQo2B67deU.safetensors', 'b3cea6789aeb58822af16ba08c4e5105d7febb840dcb67b47f426c19d1a8f209', 256136, 'phonon'),
    PinnedFile('phonon/voices/QXNr0SvkukLB4wPq.safetensors', 'https://huggingface.co/gradium/phonon-voices/resolve/da6c9ec0d47be8df5c87c730a3aa97187f3229c3/voices/QXNr0SvkukLB4wPq.safetensors', 'f390c09f5e279c0f2171995a534b92f5ca5c83443906879da68fc27445f89d89', 256136, 'phonon'),
    PinnedFile('kokoro/kokoro-v1.0.onnx', 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx', 'beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a', 325505369, 'kokoro'),
    PinnedFile('kokoro/voices-v1.0.bin', 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin', 'bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d', 28214398, 'kokoro'),
    PinnedFile('kitten/kitten_tts_2_mini.onnx', 'https://huggingface.co/KittenML/kitten-tts-2-mini/resolve/8e89ae2a718ee4bb893c67d67657e520e6112faf/kitten_tts_2_mini.onnx', 'fa821c1cdd8f7fbfdbd5d1cae0a767673871d62696b85af7db059a9bd26b42d2', 82711386, 'kitten'),
    PinnedFile('kitten/voices_en.npz', 'https://huggingface.co/KittenML/kitten-tts-2-mini/resolve/8e89ae2a718ee4bb893c67d67657e520e6112faf/voices_en.npz', '5c18573d075f53f6f218c2056dfc84ad10e976e81e23d55e5a7a6adc6e9135a4', 5747328, 'kitten'),
    PinnedFile('kitten/vocab.json', 'https://huggingface.co/KittenML/kitten-tts-2-mini/resolve/8e89ae2a718ee4bb893c67d67657e520e6112faf/vocab.json', 'b007200ac2a7973ac25c509f8346815076b9d9f33758cb0bfe4de99e2f58f851', 1324, 'kitten'),
    PinnedFile('kitten/config.json', 'https://huggingface.co/KittenML/kitten-tts-2-mini/resolve/8e89ae2a718ee4bb893c67d67657e520e6112faf/config.json', 'fb960637bf495a6cd363044ca4fb5d358cb7eba7fb3eb233c1914455f64e72fa', 18475, 'kitten'),
    PinnedFile('phonon13/model.q8.gguf', 'https://huggingface.co/gradium/phonon-13.3m-en/resolve/fb260bbbc18775db0b85c2b736fa03b855787e84/model.q8.gguf', '76451f2ac8c4657c77ecb6001ac8679e36fb1c3b443081edda525a59c9be0923', 22149792, 'phonon13'),
    PinnedFile('phonon13/config.json', 'https://huggingface.co/gradium/phonon-13.3m-en/resolve/fb260bbbc18775db0b85c2b736fa03b855787e84/config.json', '', 4342, 'phonon13'),
    PinnedFile('phonon13/tokenizer.json', 'https://huggingface.co/gradium/phonon-13.3m-en/resolve/fb260bbbc18775db0b85c2b736fa03b855787e84/tokenizer.json', '', 275519, 'phonon13'),
    PinnedFile('phonon13/tokenizer.model', 'https://huggingface.co/gradium/phonon-13.3m-en/resolve/fb260bbbc18775db0b85c2b736fa03b855787e84/tokenizer.model', '82e4572006d64d483317074c22c368e87779640b6f3a9dcd07b7caae32b030ce', 65045, 'phonon13'),
    PinnedFile('phonon13/default-voice.safetensors', 'https://huggingface.co/gradium/phonon-13.3m-en/resolve/fb260bbbc18775db0b85c2b736fa03b855787e84/default-voice.safetensors', '6b3da6e2d796a20c51af892c482bd6509fb88267a221aff83c870843dee2a123', 256136, 'phonon13'),
    PinnedFile('phonon40/model.q8.gguf', 'https://huggingface.co/gradium/phonon-40m-en/resolve/fa0a6254060d144705ae14717075f287a2472001/model.q8.gguf', 'f6acc8f43cb296be31341b4428a6f01b6402659cd0039b624c4aea224936cf95', 74553568, 'phonon40'),
    PinnedFile('phonon40/config.json', 'https://huggingface.co/gradium/phonon-40m-en/resolve/fa0a6254060d144705ae14717075f287a2472001/config.json', '', 4634, 'phonon40'),
    PinnedFile('phonon40/tokenizer.json', 'https://huggingface.co/gradium/phonon-40m-en/resolve/fa0a6254060d144705ae14717075f287a2472001/tokenizer.json', '', 277967, 'phonon40'),
    PinnedFile('phonon40/tokenizer.model', 'https://huggingface.co/gradium/phonon-40m-en/resolve/fa0a6254060d144705ae14717075f287a2472001/tokenizer.model', '82e4572006d64d483317074c22c368e87779640b6f3a9dcd07b7caae32b030ce', 65045, 'phonon40'),
    PinnedFile('phonon40/default-voice.safetensors', 'https://huggingface.co/gradium/phonon-40m-en/resolve/fa0a6254060d144705ae14717075f287a2472001/default-voice.safetensors', '0de1098d1051686a138d068e83ff09deb5053328bc74ec9541a1fdb90bfc24da', 256136, 'phonon40'),
)
