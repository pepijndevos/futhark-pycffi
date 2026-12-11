entry test1 (a:f32) : f32 =
  a+1

entry test2 (a: []i32) : i32 =
  reduce (+) 0 a

entry test3 (a: []i32) : []i32 =
  scan (+) 0 a

entry test4 (a:f32) (b:f32) : (f32, f32) =
  (a+b, a-b)

entry test5 (a:[][]u64) : [][]u64 =
  map (map (*2)) a

entry test6 (a:i8) : [](i8, i8) =
  let iot = iota (i64.i8 a)
  in map (\x -> (x, -x)) <| (map i8.i64 iot)

entry test7 (a: [](i8, i8)) : ([]i8, []i8) =
  unzip a

entry test8 (x: bool): bool =
  !x

entry test9 (a: [5]i32): i32 =
  reduce (+) 0 a

type testOpaque = {testfield:i32}
entry test10a (a: i32) : testOpaque = {testfield = a}
entry test10b (a:testOpaque) : i32 = a.testfield

entry issue25 [m] (xxx: [m]i32): [m]i32 =
  map (\i -> xxx[100 + i]) xxx

entry test11 (p: (f32, i32)) : f32 = p.0 + f32.i32 p.1

entry test12 (p: ([]i32, i64)) : i32 = reduce (+) 0 p.0 + i32.i64 p.1

entry test13 (p: ((i32, i32), bool)) : i32 = if p.1 then p.0.0 else p.0.1

entry issue25_scalar [m] (xxx: [m]i32): i32 =
  i32.sum (map (\i -> xxx[100 + i]) xxx)
