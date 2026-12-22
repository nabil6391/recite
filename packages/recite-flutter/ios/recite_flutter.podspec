Pod::Spec.new do |s|
  s.name             = 'recite_flutter'
  s.version          = '0.1.2'
  s.summary          = 'Flutter FFI bindings for recite-core (Rust).'
  s.description      = 'Cross-platform on-device Quran recitation tracking engine.'
  s.homepage         = 'https://recite.nabilmh.com'
  s.license          = { :file => '../LICENSE' }
  s.author           = { 'Nabil Mosharraf' => 'nabil@nabilmh.com' }
  s.source           = { :path => '.' }
  s.source_files     = 'Classes/**/*'
  s.platform         = :ios, '12.0'
  s.vendored_frameworks = 'ReciteCore.xcframework'
  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'EXCLUDED_ARCHS[sdk=iphonesimulator*]' => 'i386',
  }
  s.user_target_xcconfig = {
    'STRIP_STYLE' => 'non-global',
  }
  s.dependency 'Flutter'
  s.swift_version = '5.0'
end
