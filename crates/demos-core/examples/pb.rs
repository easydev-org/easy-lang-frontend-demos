fn main(){
  let php = demos_core::brace::Syntax{ decl_keywords:&["$", "let", "var"], func_keyword:"function", class_keyword:"class", semicolon_optional:true, print_builtin:"echo", types:demos_core::TypeStrategy::Dynamic, generics:demos_core::GenericsStrategy::DynamicMap, memory:demos_core::MemoryModel::Dynamic, implicit_return:false };
  match demos_core::brace::parse("function main() { $a = \"ab\"; $b = \"cd\"; echo $a . $b; }",&php){Ok(a)=>println!("parse OK, body={:#?}", a.funcs[0].body),Err(e)=>println!("ERR {e}")}
}
