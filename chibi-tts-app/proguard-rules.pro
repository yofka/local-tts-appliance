# Keep JNI entry points and kotlinx.serialization models for Release R8 builds
-keep class com.wearai.localtts.chibi.ChibiNativeBridge {
    native <methods>;
}
-keepattributes *Annotation*, InnerClasses
-keep class com.wearai.localtts.chibi.**$$serializer { *; }
-keepclassmembers class com.wearai.localtts.chibi.** {
    *** Companion;
}
