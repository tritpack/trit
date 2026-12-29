# things to try

- repeat the same tests on enwik9 and larger files. count how often the
  ternary model wins and record size, speed and peak memory both ways.
- profile baseline decoding on linux x86-64. compare avx2 with the scalar
  version on the same machine.
- measure how much the current pipeline helps when the input is a slow pipe.
- train separate models on text, code and structured data. keep whole files
  out of training for the final comparison. count the weights in the size
  and keep old archives readable.
- work out how to seek, check a range and identify an external dictionary
  before changing the format again. keep pipes working.
