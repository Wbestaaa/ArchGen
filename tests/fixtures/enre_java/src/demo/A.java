package demo;

import lib.B;

public final class A {
    private final B helper = new B();

    public String value(String prefix, int limit) {
        String bodyCanary = "JAVA_METHOD_BODY_MUST_NOT_APPEAR";
        return helper.join(prefix, limit) + B.VALUE + bodyCanary;
    }
}
