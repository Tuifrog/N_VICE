# N_VICE · Preview 76.2

Camada de compatibilidade para Windows x64 baseada no [JAXE](README.upstream.md). Esta versão busca reduzir o consumo de RAM e as pausas na primeira utilização dos pipelines, mantendo os parâmetros gráficos do usuário.

## O que mudou

- O núcleo antecipa até 512 pipelines com base no histórico de espera. Com histórico suficiente, prioriza as combinações já usadas e reduz a compilação em segundo plano.
- Pipelines com estados gráficos idênticos compartilham memória. A leitura do cache reaproveita o índice e evita cópias de registros já gravados.
- A aba **Desempenho** mostra o percentual de quadros dentro de 33,33 ms, o pior 1% low por janela de cinco segundos e as pausas de pelo menos 100 ms.

## Resultados

O teste de leitura do cache usou 88.563 registros e 169.806 referências, com quatro execuções por versão. As referências coincidiram em todas as execuções.

| Mediana | Preview 76.1 | Preview 76.2 |
| --- | ---: | ---: |
| Pico de RAM residente | 364,7 MiB | 266,3 MiB |
| Tempo de leitura e resolução | 1.393 ms | 1.339 ms |

A redução de **27% no pico de RAM** foi medida nessa etapa. O consumo durante a partida ainda precisa ser medido. Na compilação local, 479 testes automatizados passaram. A Radeon RX 9060 XT confirmou os oito casos de precisão FP16 em Wave64.

## Próximas melhorias

- Validar a meta de **30 FPS mínimos** em cidades e deslocamentos rápidos, acompanhando o 1% low e as pausas em áreas inéditas.
- Medir RAM e VRAM em sessões longas e em GPUs de 8 GB.
- Corrigir três shaders de malha com saída acima de 32 KiB e validar a fidelidade de sombras, iluminação e texturas.

## Compilação

Com Rust, Visual Studio C++, SDK do Windows e DXC instalados, execute na raiz do projeto.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\release\Build-N_VICE.ps1
```

Use uma instalação compatível com as DLLs do runtime. Abra **N_VICE Launcher.cmd** na pasta **release**. Preserve o cache e o arquivo **jaxe.ini**. O limite antigo de 256 pipelines passa para 512 na primeira abertura e pode ser ajustado depois.

O repositório não inclui o jogo, saves ou DLLs externas do runtime. Consulte a [licença GPL-3.0-or-later](LICENSE) e os [créditos do projeto original](README.upstream.md).
