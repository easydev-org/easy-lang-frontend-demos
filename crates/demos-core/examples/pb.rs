fn main(){
  // use cimo's own parser entry
  let r = cimo::parse("int main(){ int a[3] = [3,1,4]; int s=0; for (int x : a) { s = s + x; } print(s); return 0; }");
  match r { Ok(_)=>println!("OK"), Err(e)=>println!("ERR {e}") }
}
